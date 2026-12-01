"""Malaysia GDP Predictor — PCA + Neural Network forecast app."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
OUT  = ROOT / "outputs"

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Malaysia GDP Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Design system ──────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ---- Base ---- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', system-ui, sans-serif;
}

.stApp {
    background: #0d1117;
    color: #e6edf3;
}

.block-container {
    max-width: 1280px;
    padding: 0 2rem 3rem;
    margin: 0 auto;
}

/* ---- Hero banner ---- */
.hero {
    background: linear-gradient(135deg, #0f2037 0%, #0d1f35 60%, #091929 100%);
    border: 1px solid #1e3a5f;
    border-radius: 16px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(31,139,255,0.08) 0%, transparent 70%);
    pointer-events: none;
}
.hero-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #3b82f6;
    margin-bottom: 0.6rem;
}
.hero h1 {
    font-size: 2.4rem;
    font-weight: 700;
    color: #f0f6ff;
    margin: 0 0 0.5rem;
    line-height: 1.1;
    letter-spacing: -0.02em;
}
.hero-sub {
    color: #8b98a9;
    font-size: 0.95rem;
    margin: 0;
    max-width: 600px;
    line-height: 1.6;
}
.hero-badges {
    display: flex;
    gap: 0.6rem;
    margin-top: 1.4rem;
    flex-wrap: wrap;
}
.badge {
    background: rgba(59,130,246,0.12);
    border: 1px solid rgba(59,130,246,0.25);
    color: #93c5fd;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    padding: 4px 10px;
    border-radius: 20px;
    letter-spacing: 0.04em;
}
.badge-green {
    background: rgba(34,197,94,0.1);
    border-color: rgba(34,197,94,0.25);
    color: #86efac;
}
.badge-amber {
    background: rgba(245,158,11,0.1);
    border-color: rgba(245,158,11,0.25);
    color: #fcd34d;
}

/* ---- Metric cards ---- */
div[data-testid="stMetric"] {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 12px;
    padding: 1.2rem 1.4rem !important;
}
div[data-testid="stMetricValue"] {
    font-size: 1.9rem !important;
    font-weight: 700 !important;
    color: #f0f6ff !important;
    letter-spacing: -0.02em;
}
div[data-testid="stMetricLabel"] {
    font-size: 0.75rem !important;
    font-weight: 500 !important;
    color: #6e7681 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
div[data-testid="stMetricDelta"] {
    font-size: 0.82rem !important;
    font-weight: 500 !important;
}

/* ---- Tabs ---- */
div[data-testid="stTabs"] [role="tablist"] {
    gap: 0.25rem;
    border-bottom: 1px solid #21262d;
    padding-bottom: 0;
}
div[data-testid="stTabs"] button[role="tab"] {
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    color: #6e7681 !important;
    padding: 0.6rem 1.1rem !important;
    border-radius: 8px 8px 0 0 !important;
    border: none !important;
    background: transparent !important;
    letter-spacing: 0.01em;
}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: #f0f6ff !important;
    background: #161b22 !important;
    border-bottom: 2px solid #3b82f6 !important;
}

/* ---- Section headings ---- */
h2 {
    font-size: 1.3rem !important;
    font-weight: 700 !important;
    color: #f0f6ff !important;
    letter-spacing: -0.01em !important;
    margin-top: 1.5rem !important;
    margin-bottom: 0.4rem !important;
}
h3 {
    font-size: 1rem !important;
    font-weight: 600 !important;
    color: #c9d1d9 !important;
    margin-top: 1.2rem !important;
}

/* ---- Data tables ---- */
div[data-testid="stDataFrame"] {
    border: 1px solid #21262d !important;
    border-radius: 10px !important;
    overflow: hidden;
}
div[data-testid="stDataFrame"] th {
    background: #161b22 !important;
    color: #6e7681 !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
div[data-testid="stDataFrame"] td {
    color: #e6edf3 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12.5px !important;
}

/* ---- Callout / info box ---- */
div[data-testid="stAlert"] {
    border-radius: 10px !important;
    border-width: 1px !important;
    font-size: 0.875rem !important;
}

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
    background: #0d1117 !important;
    border-right: 1px solid #21262d !important;
}

/* ---- Sliders ---- */
div[data-testid="stSlider"] label {
    color: #c9d1d9 !important;
    font-weight: 500 !important;
}

/* ---- Expander ---- */
div[data-testid="stExpander"] {
    border: 1px solid #21262d !important;
    border-radius: 10px !important;
    background: #161b22 !important;
}
div[data-testid="stExpander"] summary {
    color: #c9d1d9 !important;
    font-weight: 600 !important;
}

/* ---- Divider ---- */
hr {
    border-color: #21262d !important;
    margin: 1.5rem 0 !important;
}

/* ---- Forecast year pill ---- */
.year-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #1a2740;
    border: 1px solid #1e3a5f;
    border-radius: 20px;
    padding: 4px 14px 4px 10px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 13px;
    font-weight: 600;
    color: #60a5fa;
    margin-bottom: 1.2rem;
}
.dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    background: #3b82f6;
    display: inline-block;
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.3; }
}
</style>
""", unsafe_allow_html=True)

# ── Guard: check outputs exist ──────────────────────────────────────────────
if not (OUT / "data_evaluation.json").exists():
    st.error("Run the pipeline first: `python src/pca_nn.py`")
    st.stop()

profile = json.loads((OUT / "data_evaluation.json").read_text(encoding="utf-8"))

# ── Cached data loaders ────────────────────────────────────────────────────
@st.cache_data
def load(name):
    p = OUT / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

annual_fc  = load("pca_nn_annual_forecast.csv")
quarterly_fc = load("pca_nn_quarterly_forecast.csv")
actual_q   = load("pca_nn_quarterly_actuals.csv")
metrics    = load("pca_nn_metrics.csv")
annual_bt  = load("pca_nn_annual_backtest.csv")
yearly_act = load("pca_nn_annual_actuals.csv")
cutoff     = profile.get("quarterly_cutoff", "2026Q3")
METHOD     = "PCA + neural network"

forecasts  = annual_fc[annual_fc.status.eq("forecast")]
first_year = int(forecasts.forecast_year.min()) if not forecasts.empty else 2027
last_year  = int(forecasts.forecast_year.max()) if not forecasts.empty else 2031

# ── Hero ───────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero">
  <div class="hero-eyebrow">Malaysia · Economic Outlook</div>
  <h1>GDP Forecast {first_year}–{last_year}</h1>
  <p class="hero-sub">
    PCA-compressed economic indicators fed into a neural network, trained on quarterly data
    from 2015 to <strong style="color:#93c5fd">{cutoff}</strong> and projected five years ahead.
  </p>
  <div class="hero-badges">
    <span class="badge">PCA + Neural Network</span>
    <span class="badge-green">Data verified against OpenDOSM</span>
    <span class="badge-amber">Nominal RM · Current prices</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Top-level KPI row ──────────────────────────────────────────────────────
holdout_nn = metrics[
    metrics.partition.eq("holdout") & metrics.method.eq(METHOD) & metrics.horizon.eq(1)
]
holdout_naive = metrics[
    metrics.partition.eq("holdout") & metrics.method.eq("Seasonal naive") & metrics.horizon.eq(1)
]

final_fc_row  = forecasts.iloc[-1] if not forecasts.empty else None
bridge_rows   = annual_fc[annual_fc.status.eq("partial-year estimate")]

k1, k2, k3, k4 = st.columns(4)
with k1:
    if final_fc_row is not None:
        st.metric(
            f"{int(final_fc_row.forecast_year)} GDP Forecast",
            f"RM {final_fc_row.predicted_gdp_rm_trillion:.2f}T",
            f"{final_fc_row["pct_change"]:+.1f}% growth",
        )
with k2:
    if not holdout_nn.empty:
        st.metric(
            "1-Quarter Ahead MAPE",
            f"{holdout_nn.mape_pct.values[0]:.2f}%",
            "holdout 2024Q4–2026Q3",
            delta_color="off",
        )
with k3:
    if not holdout_nn.empty and not holdout_naive.empty:
        reduction = (1 - holdout_nn.mae_rm_million.values[0] / holdout_naive.mae_rm_million.values[0]) * 100
        st.metric("MAE vs Seasonal Naive", f"{reduction:.1f}% lower", "neural network vs baseline")
with k4:
    n_q = profile.get("absolute_quarters", 47)
    st.metric("Training Quarters", str(n_q), f"2015Q1 – {cutoff}")

st.divider()

# ── Tabs ───────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📈  GDP Outlook",
    "🔀  Scenario Explorer",
    "🧪  Model Reliability",
    "🗂  Data & Method",
])

# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — GDP OUTLOOK
# ═══════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown(f"""
    <div class="year-pill"><span class="dot"></span> Forecast horizon: {first_year} – {last_year}</div>
    """, unsafe_allow_html=True)

    st.write(
        "Annual GDP totals derived from quarterly neural-network predictions, expressed in "
        "ringgit at current prices (nominal). The shaded band shows the 10th–90th percentile "
        "of a 400-path residual bootstrap — not a calibrated confidence interval."
    )

    # -- 2026 partial-year note --
    if not bridge_rows.empty:
        r = bridge_rows.iloc[0]
        st.info(
            f"**{int(r.forecast_year)} is a partial year:** "
            f"RM {r.predicted_gdp_rm_trillion:.3f} trillion combining "
            f"{int(r.observed_quarters)} recorded quarter(s) with "
            f"{int(r.predicted_quarters)} predicted quarter(s). "
            "This is not a complete annual actual."
        )

    # -- Forecast table --
    display = forecasts[[
        "forecast_year", "predicted_gdp_rm_trillion", "pct_change",
        "scenario_p10_rm_million", "scenario_p90_rm_million"
    ]].copy()
    display["scenario_p10_rm_million"] /= 1e6
    display["scenario_p90_rm_million"] /= 1e6
    display.columns = [
        "Year", "Forecast GDP (RM trillion)", "Growth (%)",
        "Scenario Low (RM trillion)", "Scenario High (RM trillion)"
    ]
    st.dataframe(
        display, hide_index=True, width="stretch",
        column_config={
            col: st.column_config.NumberColumn(format="%.3f")
            for col in display.columns if col != "Year"
        },
    )

    # -- Chart --
    fig = go.Figure()

    # Historical actuals
    fig.add_trace(go.Scatter(
        x=yearly_act.year, y=yearly_act.gdp_rm_million / 1e6,
        name="Recorded annual GDP",
        mode="lines+markers",
        line=dict(color="#3b82f6", width=2.5),
        marker=dict(size=5, color="#3b82f6"),
    ))

    # Scenario band (P10–P90)
    fig.add_trace(go.Scatter(
        x=annual_fc.forecast_year, y=annual_fc.scenario_p90_rm_million / 1e6,
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=annual_fc.forecast_year, y=annual_fc.scenario_p10_rm_million / 1e6,
        fill="tonexty",
        fillcolor="rgba(59,130,246,0.1)",
        line=dict(width=0),
        name="P10–P90 scenario range",
    ))

    # Bridge from last actual → first forecast
    anchor = yearly_act.iloc[-1]
    bridge_x = [int(anchor.year)] + annual_fc.forecast_year.astype(int).tolist()
    bridge_y = [float(anchor.gdp_rm_million) / 1e6] + annual_fc.predicted_gdp_rm_trillion.tolist()
    fig.add_trace(go.Scatter(
        x=bridge_x, y=bridge_y,
        name="PCA + neural network forecast",
        mode="lines+markers",
        line=dict(color="#f59e0b", width=2.5, dash="dash"),
        marker=dict(size=7, color="#f59e0b", symbol="circle-open", line=dict(width=2)),
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui", color="#8b98a9", size=12),
        yaxis=dict(
            title="Nominal GDP (RM trillion)",
            gridcolor="#1e262f",
            zerolinecolor="#1e262f",
            tickfont=dict(family="JetBrains Mono"),
        ),
        xaxis=dict(title="Year", gridcolor="#1e262f", tickformat="d"),
        hovermode="x unified",
        legend=dict(
            orientation="h", y=-0.18, x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12),
        ),
        height=460,
        margin=dict(t=20, b=20, l=0, r=0),
    )
    st.plotly_chart(fig, width="stretch")

    # -- Five-year uncertainty note --
    year_five = annual_bt[annual_bt.method.eq(METHOD) & annual_bt.horizon_years.eq(5)] if not annual_bt.empty else pd.DataFrame()
    if not year_five.empty:
        st.warning(
            f"**Five-year uncertainty is high.** In the only complete five-year historical test "
            f"available, the year-5 annual error was **{year_five.ape_pct.iloc[0]:.1f}%**. "
            "The shaded band is a residual-bootstrap scenario spread — not a calibrated confidence interval. "
            "Long-horizon forecasts should be interpreted as directional, not precise."
        )

    st.download_button(
        "⬇  Download annual forecast CSV",
        annual_fc.to_csv(index=False),
        file_name="malaysia_gdp_pca_nn_forecast.csv",
        mime="text/csv",
    )

    # -- Quarterly detail expander --
    with st.expander("Quarterly actuals and forecast path"):
        fig_q = go.Figure()
        fig_q.add_trace(go.Scatter(
            x=actual_q.quarter, y=actual_q.gdp_rm_million / 1000,
            name="Recorded (RM billion)",
            mode="lines",
            line=dict(color="#3b82f6", width=2),
        ))
        fig_q.add_trace(go.Scatter(
            x=quarterly_fc.quarter, y=quarterly_fc.prediction_rm_million / 1000,
            name="Predicted (RM billion)",
            mode="lines",
            line=dict(color="#f59e0b", width=2, dash="dash"),
        ))
        fig_q.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#8b98a9"),
            yaxis=dict(title="Nominal GDP (RM billion)", gridcolor="#1e262f"),
            xaxis=dict(title="Quarter", gridcolor="#1e262f"),
            height=360,
            margin=dict(t=10, b=10, l=0, r=0),
        )
        st.plotly_chart(fig_q, width="stretch")
        st.dataframe(quarterly_fc, hide_index=True, width="stretch")

# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — SCENARIO EXPLORER
# ═══════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("Scenario Explorer")
    st.write(
        "Adjust the annual growth assumption to see how a different trajectory changes the "
        "five-year GDP path. This is a compound-growth what-if, not a model re-run."
    )
    st.info(
        "**This is a manual scenario tool — not a policy model.** "
        "The slider adjusts your assumed growth rate. It does not simulate the effect of "
        "government actions. Use separate economic evidence to assess specific policies."
    )

    adjustment = st.slider(
        "Change in annual GDP growth (percentage points)",
        min_value=-5.0, max_value=5.0, value=0.0, step=0.25,
        help="+1.0 adds one percentage point to each forecast year's growth rate.",
    )

    scenario = annual_fc[annual_fc.status.eq("forecast")].copy().sort_values("forecast_year")

    if not bridge_rows.empty:
        previous = float(bridge_rows.iloc[-1].predicted_gdp_rm_trillion)
    elif not yearly_act.empty:
        previous = float(yearly_act.iloc[-1].gdp_rm_million) / 1e6
    else:
        previous = 2.0

    values = []
    for row in scenario.itertuples():
        previous *= 1 + (float(row.pct_change) + adjustment) / 100
        values.append(previous)

    scenario["Your scenario (RM trillion)"] = values
    scenario["Difference (RM billion)"] = (
        scenario["Your scenario (RM trillion)"] - scenario.predicted_gdp_rm_trillion
    ) * 1000

    # -- Summary metrics --
    last = scenario.iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Final year", str(int(last.forecast_year)))
    c2.metric("Your scenario", f"RM {last['Your scenario (RM trillion)']:.3f}T")
    c3.metric("vs Baseline forecast", f"RM {last['Difference (RM billion)']:+.1f}B")

    # -- Chart --
    chart = go.Figure()
    chart.add_trace(go.Scatter(
        x=scenario.forecast_year, y=scenario.predicted_gdp_rm_trillion,
        name="Baseline forecast",
        mode="lines+markers",
        line=dict(color="#3b82f6", width=2.5),
        marker=dict(size=7),
    ))
    chart.add_trace(go.Scatter(
        x=scenario.forecast_year, y=scenario["Your scenario (RM trillion)"],
        name=f"Your scenario ({adjustment:+.2f}pp)",
        mode="lines+markers",
        line=dict(color="#f59e0b", width=2.5, dash="dash"),
        marker=dict(size=7),
    ))
    chart.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#8b98a9"),
        yaxis=dict(title="GDP (RM trillion, nominal)", gridcolor="#1e262f"),
        xaxis=dict(title="Year", gridcolor="#1e262f", tickformat="d"),
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.18, bgcolor="rgba(0,0,0,0)"),
        height=400,
        margin=dict(t=10, b=10, l=0, r=0),
    )
    st.plotly_chart(chart, width="stretch")
    st.caption(
        "Each year: prior GDP × (1 + baseline growth rate + your adjustment). "
        "Differences compound. The starting point is the latest annual estimate."
    )

    results = scenario[[
        "forecast_year", "predicted_gdp_rm_trillion",
        "Your scenario (RM trillion)", "Difference (RM billion)"
    ]].copy()
    results.columns = ["Year", "Baseline (RM trillion)", "Your Scenario (RM trillion)", "Difference (RM billion)"]
    st.dataframe(results, hide_index=True, width="stretch",
        column_config={
            col: st.column_config.NumberColumn(format="%.3f")
            for col in results.columns if col != "Year" and "Difference" not in col
        })
    st.download_button("⬇  Download scenario", results.to_csv(index=False), "gdp_scenario.csv", "text/csv")

# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL RELIABILITY
# ═══════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("Model Reliability")
    st.write(
        "Expanding-origin backtests: each forecast origin fits the imputer, scaler, PCA and "
        "neural network only on data available at that point. No future actuals are consumed. "
        "Settings were fixed before evaluation began."
    )

    holdout_all = metrics[metrics.partition.eq("holdout")].copy()

    # -- One-quarter-ahead metrics --
    st.subheader(f"One quarter ahead — holdout {profile.get('holdout_start','?')} – {profile.get('holdout_end','?')}")
    st.caption("Eight sequential forecasts. Each fit uses actuals available before its own origin.")

    holdout_q1 = holdout_all[holdout_all.horizon.eq(1)].copy()
    holdout_q1["MAE (RM billion)"]  = holdout_q1.mae_rm_million / 1000
    holdout_q1["RMSE (RM billion)"] = holdout_q1.rmse_rm_million / 1000
    holdout_q1["MAPE (%)"]          = holdout_q1.mape_pct

    st.dataframe(
        holdout_q1[["method", "n", "MAE (RM billion)", "RMSE (RM billion)", "MAPE (%)"]],
        hide_index=True, width="stretch",
        column_config={
            "MAE (RM billion)":  st.column_config.NumberColumn(format="%.2f"),
            "RMSE (RM billion)": st.column_config.NumberColumn(format="%.2f"),
            "MAPE (%)":          st.column_config.NumberColumn(format="%.2f"),
        },
    )

    if not holdout_nn.empty and not holdout_naive.empty:
        m1, m2, m3 = st.columns(3)
        m1.metric("Neural Network MAPE", f"{holdout_nn.mape_pct.values[0]:.2f}%", "1-quarter ahead")
        m2.metric("Seasonal Naive MAPE", f"{holdout_naive.mape_pct.values[0]:.2f}%", "baseline")
        m3.metric("MAE reduction vs Naive",
                  f"{(1-holdout_nn.mae_rm_million.values[0]/holdout_naive.mae_rm_million.values[0])*100:.1f}%",
                  "neural network wins")

    st.caption("MAPE = mean absolute percentage error. It is not an accuracy percentage or a five-year guarantee.")

    # -- Five-year annual backtest --
    st.subheader("Five-year annual backtest from 2020 Q4")
    st.write(
        "Only data through 2020 Q4 was fitted for this test. All 20 quarters (2021–2025) were "
        "predicted recursively, then summed to annual figures. This provides one complete "
        "five-calendar-year window."
    )

    if not annual_bt.empty:
        long = annual_bt[annual_bt.origin.eq("2020Q4") & annual_bt.method.eq(METHOD)].copy()
        long["Actual (RM trillion)"]    = long.actual_rm_million / 1e6
        long["Predicted (RM trillion)"] = long.prediction_rm_million / 1e6
        st.dataframe(
            long[["target_year", "horizon_years", "Actual (RM trillion)", "Predicted (RM trillion)", "ape_pct"]],
            hide_index=True, width="stretch",
            column_config={
                "Actual (RM trillion)":    st.column_config.NumberColumn(format="%.3f"),
                "Predicted (RM trillion)": st.column_config.NumberColumn(format="%.3f"),
                "ape_pct":                 st.column_config.NumberColumn(label="APE (%)", format="%.2f"),
            },
        )

    # -- Error by horizon chart --
    dev_nn = metrics[metrics.partition.eq("development") & metrics.method.eq(METHOD)].copy()
    if not dev_nn.empty:
        fig_err = go.Figure()
        fig_err.add_trace(go.Bar(
            x=dev_nn.horizon,
            y=dev_nn.mape_pct,
            marker_color="#3b82f6",
            name="MAPE by horizon (development)",
        ))
        fig_err.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#8b98a9"),
            xaxis=dict(title="Forecast horizon (quarters)", gridcolor="#1e262f", tickformat="d"),
            yaxis=dict(title="MAPE (%)", gridcolor="#1e262f"),
            height=320,
            margin=dict(t=10, b=10, l=0, r=0),
        )
        st.plotly_chart(fig_err, width="stretch")
        st.caption("MAPE increases with horizon — expected for sequential recursive forecasting.")

    with st.expander("All horizons and baseline comparisons"):
        st.dataframe(metrics, hide_index=True, width="stretch")
        st.caption("Overlapping origins are dependent observations. n counts predictions, not independent replications.")
        bt_all = load("pca_nn_backtest.csv")
        if not bt_all.empty:
            st.download_button("⬇  Download all backtests", bt_all.to_csv(index=False),
                               "malaysia_gdp_backtests.csv", "text/csv")

# ═══════════════════════════════════════════════════════════════════════════
# TAB 4 — DATA & METHOD
# ═══════════════════════════════════════════════════════════════════════════
with tab4:
    st.header("Data & Method")

    c_a, c_b = st.columns(2)
    with c_a:
        st.subheader("Annual source (Kaggle)")
        st.write(
            f"**{profile.get('annual_malaysia_rows',52)} Malaysia records**, "
            f"{profile.get('annual_years',[1970,2021])[0]}–{profile.get('annual_years',[1970,2021])[1]}. "
            "Formally unspecified unit — numerically consistent with USD after FX conversion "
            f"within **{profile.get('currency_reconciliation_max_abs_pct',0):.3f}%**. "
            "Not spliced with RM quarterly series."
        )
    with c_b:
        st.subheader("Quarterly source (OpenDOSM)")
        official = profile.get("official_csv_verification", {})
        if official.get("status") == "checked" and official.get("max_value_difference") == 0:
            st.success(
                f"All {official.get('local_rows',136)} quarterly rows matched the official "
                "OpenDOSM download. RM million, nominal (current prices)."
            )
        else:
            st.info("Official-source comparison was unavailable or incomplete.")
        st.markdown("[OpenDOSM source](https://open.dosm.gov.my/data-catalogue/gdp_qtr_nominal)")

    st.divider()

    # -- Annual indicator audit --
    st.subheader("Annual economic indicators — retrospective test")
    ann_eval = load("annual_pca_nn_backtest.csv")
    if not ann_eval.empty:
        past = ann_eval[ann_eval.partition.eq("holdout")]
        if not past.empty:
            ann_persist = np.mean(
                np.abs(past.actual_source_units - past.persistence_source_units) / past.actual_source_units
            ) * 100
            st.write(
                f"Annual holdout 2017–2021: neural network MAPE **{past.ape_pct.mean():.2f}%**; "
                f"persistence **{ann_persist:.2f}%**. "
                "The annual neural network does not beat persistence in this window."
            )
        st.dataframe(load("annual_indicator_audit.csv"), hide_index=True, width="stretch")

    st.divider()

    # -- PCA section --
    st.subheader("What PCA contributes")
    n_comp = profile.get("pca_components", 8)
    var_total = sum(profile.get("pca_explained_variance", [])) * 100
    st.write(
        f"The final quarterly model compresses inputs into **{n_comp} principal components**, "
        f"retaining **{var_total:.2f}%** of standardized input variance. "
        "That percentage reflects retained input variation — not forecast accuracy. "
        "PCA is re-fitted inside every historical training prefix."
    )

    var_vals = [v * 100 for v in profile.get("pca_explained_variance", [])]
    if var_vals:
        fig_pca = go.Figure(go.Bar(
            x=[f"PC{i+1}" for i in range(len(var_vals))],
            y=var_vals,
            marker_color=["#3b82f6" if i < 4 else "#1e3a5f" for i in range(len(var_vals))],
            text=[f"{v:.1f}%" for v in var_vals],
            textposition="outside",
            textfont=dict(color="#8b98a9", size=11),
        ))
        fig_pca.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#8b98a9"),
            yaxis=dict(title="Variance explained (%)", gridcolor="#1e262f"),
            xaxis=dict(gridcolor="rgba(0,0,0,0)"),
            height=280,
            margin=dict(t=20, b=10, l=0, r=0),
            showlegend=False,
        )
        st.plotly_chart(fig_pca, width="stretch")

    loadings = load("pca_nn_loadings.csv")
    if not loadings.empty:
        with st.expander("PCA loadings table"):
            st.dataframe(loadings, hide_index=True, width="stretch")

    st.caption(
        f"Neural network: one hidden layer of four tanh units, L2 regularization, fixed seed. "
        f"Convergence warnings: {profile.get('total_convergence_warnings', 0)}."
    )

    st.divider()

    # -- Limitations --
    st.subheader("Known limitations")
    for lim in profile.get("limitations", []):
        st.markdown(f"- {lim}")

    st.download_button(
        "⬇  Download data evaluation JSON",
        json.dumps(profile, indent=2),
        file_name="data_evaluation.json",
        mime="application/json",
    )
