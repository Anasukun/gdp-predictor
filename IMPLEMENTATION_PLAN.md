# Malaysia GDP Predictor: implemented PCA + neural-network workflow

This specification supersedes the earlier annual Random Forest plan. The user's current request authorizes evaluating the supplied data, implementing PCA and a neural network, and predicting the next five years. Primary result: nominal Malaysian GDP for 2027-2031 in RM million/trillion, anchored to the actual 2026 Q3 cutoff.

## Phase 1: inspect and preserve sources - complete

Inspect all headers, all Malaysia annual records and all three quarterly series. Keep non-Malaysia observations out of model fitting. Keep one copy of each raw input in `data/`. Record input paths and SHA-256 hashes. Verify local quarterly observations against the official OpenDOSM download without replacing the raw source.

Implementation: `read_sources()` and `run_analysis()` in `src/pca_nn.py`.

Acceptance: 52 consecutive Malaysia annual rows; 47 consecutive positive GDP quarters; unique series/quarter keys; finite numeric observations; 136/136 quarterly rows matching the official download. The other-country rows are counted as source context and excluded from the Malaysia analysis.

## Phase 2: reconcile units and evaluate indicators - complete

Profile every annual economic column for missingness, variation, negative values and ranges. Compare GDP times exchange rate divided by one million with complete annual OpenDOSM totals. Check both supplied quarterly growth series against growth computed from absolute GDP.

Findings: one missing 1970 inventory value; AMA and IMF rates duplicate one another; annual GDP numerically consistent with USD after conversion, maximum overlap discrepancy 0.210%. Formal annual unit metadata remains absent. Quarterly metadata establishes nominal RM million. Never splice unmatched currencies or treat a partial annual sum as a full actual.

Deliverables: `annual_indicator_audit.csv`, `source_reconciliation.csv`, `data_evaluation.json`.

## Phase 3: training-only transformations and PCA - complete

Construct quarterly features from the last nine GDP levels: eight log changes, latest log year-on-year change, and two next-quarter seasonal terms. Each supervised target is the next log change. Fit imputer, scaler, PCA and target scaler on the training prefix only. Retain at least 95% of standardized feature variance. Do not include future GDP or future economic indicators.

For annual retrospective analysis, use all varying indicators except duplicate AMA exchange rate. Construct signed-log changes using the current and previous annual records, plus the current log GDP level. The target is the following year's log GDP change. Impute missing feature values only inside each training fit.

Deliverables: fitted preprocessing in saved bundles; `pca_nn_loadings.csv`; annual backtest.

## Phase 4: neural-network and mathematical baselines - complete

Use a fixed four-unit tanh MLP with L-BFGS, L2 alpha 1, seed 42, no random early stopping. Standardize its target. Compare against PCA + ridge, seasonal naive and seasonal drift. Forecast positive GDP by multiplying the previous level by the exponential of the predicted log change. Raise on invalid generated values rather than silently clipping them.

No broad parameter search, synthetic training observations, other-country pooling or future-exogenous-data invention. Current settings and seed are stored in the model pipeline. PCA is dimension reduction; the neural network produces predictions.

## Phase 5: chronological one- to twenty-quarter evaluation - complete

Begin expanding-origin quarterly tests after 24 observations. At each origin, fit entirely on its past; recursively predict up to 20 quarters or the remaining observed history. Assign reporting partitions by target quarter: last eight quarters are the holdout, older ones are development. Do not tune after seeing holdout results. Sequential one-step evaluation may use earlier holdout actuals once they precede a later forecast origin; multi-step paths never consume future actuals.

Report per-method/per-horizon count, MAE, RMSE and MAPE, and save every prediction. Compare complete four-quarter calendar-year totals from fixed Q4 origins. Only one full five-calendar-year test exists here: origin 2020 Q4, targets 2021-2025. Latest-vintage backtesting is subject to revisions and unknown release timing.

Measured quarterly holdout MAPE: NN 1.66%, PCA + ridge 1.92%, seasonal drift 3.22%, seasonal naive 6.14%. Measured NN year-five annual error in the single full test: 19.75%. Annual-indicator holdout MAPE: NN 7.42%, persistence 7.28%. Keep the poorer long-horizon and annual-model results visible.

Deliverables: `pca_nn_backtest.csv`, `pca_nn_metrics.csv`, `pca_nn_holdout_predictions.csv`, `pca_nn_annual_backtest.csv`, `annual_pca_nn_backtest.csv`.

## Phase 6: five future calendar years and scenarios - complete

Fit the final NN on all observed quarterly data, separately from the pre-holdout model. Starting from actual 2026 Q3, predict the missing Q4 and then 2027-2031, 21 quarters in total. Recompute lagged changes from each recursive prediction; never relabel projected 2022-2026 values as observed inputs.

Sum four predicted quarters for each forecast year. Keep 2026's three-actual-plus-one-predicted estimate separately labeled. Show nominal annual growth. Generate 400 recursive residual-bootstrap paths with four-quarter blocks; label P10-P90 spreads as scenarios, not calibrated intervals.

Deliverables: `pca_nn_pipeline.joblib`, `pca_nn_eval_pipeline.joblib`, `pca_nn_quarterly_forecast.csv`, `pca_nn_annual_forecast.csv`.

## Phase 7: update the application and documentation - complete

Streamlit views: five-year forecast, historical evaluation, data/PCA. Show current RM units, actual cutoff, partial-year bridge, point predictions, scenario ranges, every baseline's historical error, separate annual-model results, PCA loadings and source verification. Export forecasts and backtests. Do not show legacy annual-model outputs in the current app.

Run `python src/pca_nn.py`, then `python -m streamlit run src/app.py`. See README for mathematics, measured values, artifacts and limitations.

## Phase 8: verify the revised workflow - complete

55 tests passed. Tests include changing future actual GDP to ensure earlier forecast paths stay unchanged; checking scaler/PCA training prefixes; checking every recursive step and calendar-year sum; rejecting duplicate quarters; verifying source unit conversion and distinct model cutoff metadata; and running all Streamlit views without exceptions. Legacy tests remain for historical helpers.

Raw source files are unchanged. No five-year accuracy guarantee or calibrated interval coverage is established. A single long historical window and fewer than 50 observed quarters are material limits of the forecast.
