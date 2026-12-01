# Malaysia GDP Predictor

Malaysia-only nominal GDP forecasts for **2027-2031**, using actual quarterly data through **2026 Q3**, standardized PCA, and a small feedforward neural network. The missing 2026 Q4 is predicted separately before summing the five future calendar years. Nominal means current prices, including price effects; these are not inflation-adjusted real GDP forecasts.

## Run the Next.js website

Install Node.js 20.9 or later, then run from the project root:

```powershell
npm ci
npm run dev
```

Open `http://localhost:3000`. GDP Outlook starts with annual growth and offers separate charts for the size of the economy and growth capacity. Scenario Explorer compares your growth assumption with the model, and AI Decision Support shows which indicators to investigate for that scenario.

Run `npm run typecheck` and `npm run build` to check and create the static site in `out/`. To preview the export locally, stop the development server and run `python -m http.server 3000 --bind 127.0.0.1 --directory out`. Host `out/` at the root of a static website or CDN. The build uses committed data files and does not fetch updates or train models.

## Refresh the data or run the legacy app

```powershell
python -m pip install -r requirements.txt
python src/pca_nn.py
npm run refresh:real-gdp
npm run build
```

The real GDP refresh script downloads the [OpenDOSM annual real GDP series](https://open.dosm.gov.my/data-catalogue/gdp_gni_annual_real). The [BNM potential growth figures](https://www.bnm.gov.my/en/news-publications/all-publications/economic-monetary-review/economic-monetary-review-2025/outlook-policy-in-2026/) are manually transcribed with their publication and period in `data/bnm_potential_growth.json`. When updating that file, record published estimates and projections separately, and preserve gaps for years without a published figure.

Run `python -m streamlit run src/app.py` to open the legacy website. The Python suites can be run with `python -m pytest -q` in an existing analysis workspace. Some legacy suites require local generated files ignored by Git.

The data audit and training run saves reproducible outputs without editing either raw CSV. Run it again after updating data. The script uses root CSVs first and falls back to `data/` only if a root file is absent. Root and `data/` copies matched at this review. Direct script execution works with this computer's isolated Python configuration.

## What was evaluated

- The annual file has 52 Malaysia records, 1970-2021. All economic indicators were profiled; constant metadata and the duplicate AMA exchange rate are excluded from modelling. The one missing inventory value remains missing and is handled only by a training-fitted imputer.
- The quarterly file has 47 absolute GDP observations plus 43 year-on-year and 46 quarter-on-quarter growth records. All **136 local records exactly matched the official CSV** at this run. Growth rates recomputed from GDP agree within 0.05 percentage points, consistent with the supplied rates' one-decimal rounding.
- [OpenDOSM metadata](https://open.dosm.gov.my/data-catalogue/gdp_qtr_nominal) defines absolute quarterly GDP in **RM million, at current prices**. Annual totals contain four actual quarters; 2026 is never shown as a complete observed year.
- Annual-source GDP multiplied by its IMF exchange rate and divided by 1,000,000 matches overlapping OpenDOSM annual totals within **0.210%**. This supports a USD interpretation of that annual source but does not replace missing formal metadata. The annual and quarterly GDP levels are never directly spliced.

## Model and mathematics

For each quarterly forecast origin, construct eight past quarter-to-quarter log changes, the latest year-on-year log change, and sine/cosine terms for the quarter being predicted. The target is next-quarter log change:

`r[t+1] = log(GDP[t+1] / GDP[t])`

The pipeline is training-only median imputation, standardization, [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) retaining at least 95% of standardized input variance, and an [MLP neural network](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html). The target is standardized separately. The network has one four-neuron tanh layer, L2 regularization `alpha=1`, L-BFGS optimization, seed 42, and no random early-stopping split.

`estimated_GDP[t+1] = GDP[t] * exp(predicted_r[t+1])`

Subsequent quarters use previous predictions in the lag history. No unavailable population, exchange rate, or future sector figure is invented as an observed predictor. Annual GDP is the sum of four quarters. One RM trillion equals one million RM million.

PCA is a dimension-reduction step, not an independent forecasting model. The final quarterly fit retains 8 components explaining 96.61% of input variance; that is not an accuracy score.

For the separate annual-data experiment, all varying economic indicators enter as changes in signed-log values, with the last observed log GDP level. A fresh imputer/scaler/PCA/neural network is fitted at every annual origin to predict next-year log GDP growth. This is retrospective only because those indicators end in 2021.

## Measured results

All model settings were fixed before this evaluation. Expanding-origin backtests start after 24 observed quarters; each origin refits exclusively on its historical prefix. Multi-quarter paths do not consume intermediate future actuals. The latest eight target quarters, **2024 Q4-2026 Q3**, form the chronological reporting holdout. Earlier holdout observations may enter a later origin's training data once they are in its past. This is sequential evaluation, not one model frozen for all one-step scores.

| One-quarter method | Holdout MAPE | MAE, RM billion |
| --- | ---: | ---: |
| PCA + neural network | 1.66% | 8.95 |
| PCA + ridge regression | 1.92% | 10.23 |
| Seasonal drift | 3.22% | 17.05 |
| Seasonal naive | 6.14% | 32.65 |

The mathematical baselines are `GDP[q-4]` and `GDP[q-4] * exp(mean recent 12 observed log year-on-year changes)`, respectively; the latter rate is fixed at each forecast origin. PCA + ridge is a linear regression comparison using the same preprocessing.

The single complete five-calendar-year test starts at **2020 Q4** and recursively predicts 2021-2025. Its year-five annual neural-network error was **19.75%**. There is only one such complete window, so the one-quarter score does not establish five-year reliability. On the annual-indicator holdout 2017-2021, neural-network MAPE was **7.42%**, versus **7.28%** for persistence; that annual model did not improve on the baseline.

| Forecast year | Neural-network nominal GDP, RM trillion |
| --- | ---: |
| 2027 | 2.355 |
| 2028 | 2.594 |
| 2029 | 2.817 |
| 2030 | 3.077 |
| 2031 | 3.333 |

2026's estimate is RM 2.207 trillion, comprising three observed quarters and one predicted quarter. It is not included as one of the five wholly forecast years.

## Files and limitations

- `src/pca_nn.py`: current data audit, modelling, backtests, scenario simulation and exports.
- `app/`: primary Next.js dashboard, chart views, and static data downloads.
- `src/app.py`: legacy Streamlit app.
- `outputs/pca_nn_annual_forecast.csv`: five full forecast years plus any partial-year bridge, with nominal growth and residual-scenario bands.
- `outputs/pca_nn_backtest.csv`, `pca_nn_metrics.csv`, `pca_nn_annual_backtest.csv`: every origin, horizon, baseline comparison and complete calendar-year backtest.
- `outputs/pca_nn_pipeline.joblib`: final quarterly model, fitted through the actual cutoff. `pca_nn_eval_pipeline.joblib` is a separate fit ending before the last eight quarters. Saved bundles include cutoff, feature names, units and training count.
- `outputs/annual_indicator_audit.csv`, `annual_pca_nn_backtest.csv`, `source_reconciliation.csv`, `data_evaluation.json`: inspectable coverage, annual-model checks, currency reconciliation, source hashes and verification results.
- The earlier annual Random Forest/linear-model helpers and their generated files remain as historical artifacts. Their command-line training/forecast entry points now redirect users to the current engine; the current app never reads their predictions.

The P10-P90 bands are based on 400 recursive simulations drawing centered one-step log residuals in four-quarter blocks. They are descriptive scenario spreads, **not calibrated prediction intervals**; they omit many structural/policy risks. Only 23 one-step residuals are available. Overlapping backtest origins are not independent replications. Latest-vintage GDP data can be revised and does not prove actual historical publication availability. Five-year forecast errors can be substantial.

Verification: **55 tests passed**, including future-actual perturbation, training-only PCA/scaling, recursive arithmetic, duplicate-quarter rejection, annual aggregation, separate model cutoffs and Streamlit execution without exceptions. Original raw data was preserved.
