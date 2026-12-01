# Malaysia GDP: current PCA and neural-network implementation prompt

This replaces the earlier annual-only prompt. The working implementation is `src/pca_nn.py`; run `python src/pca_nn.py`, then `python -m streamlit run src/app.py`. The implemented design and measured checks are in `IMPLEMENTATION_PLAN.md` and `README.md`.

Originally adapted from [the SkillsBuild tennis planning exercise](https://github.com/academic-initiative/skillsbuild/blob/main/ai-in-sports/tennis/ai-in-sports-tennis.md#task02); the current request now requires real-data evaluation and a five-year Malaysia GDP forecast.

## Reusable prompt

```text
Review and implement the Malaysia GDP Predictor using @/Global Economy Indicators.csv and @/gdp_qtr_nominal.csv. Use Malaysia records only. Inspect all supplied columns, all Malaysia annual observations, and all quarterly series, rather than stopping at the global file's first ten records.

Audit country IDs, unique years/quarters, gaps, missing values, duplicate indicators, numeric validity, GDP units and the actual latest observation. Preserve raw source files. Use root CSVs as the canonical inputs and verify any data/ copies before treating them as interchangeable.

Check quarterly records against https://storage.dosm.gov.my/gdp/gdp_qtr_nominal.csv and use its metadata: https://open.dosm.gov.my/data-catalogue/gdp_qtr_nominal. Quarterly abs values are nominal GDP in RM million. Verify both supplied growth series mathematically. Sum only complete four-quarter years as actual annual totals.

Reconcile annual GDP against the official quarterly annual sums using the annual exchange rate and an explicit million-unit conversion. Do not infer currency from a currency-name label alone or directly splice incompatible levels. Annual-source metadata is incomplete; preserve that qualification.

Implement PCA followed by a small feedforward neural network (MLP) to predict GDP growth. PCA compresses standardized predictors; it does not independently predict GDP. Fit all preprocessing, PCA and target scaling exclusively within each historical training prefix. Keep model settings fixed and avoid random temporal splits or early-stopping validation splits.

Use eight past quarter-to-quarter log changes, the latest log year-on-year change, and seasonal sine/cosine terms. Predict next-quarter log GDP change, reconstruct the level by GDP[t] * exp(predicted change), and recurse using previous predictions. Never insert future actuals into multi-quarter paths. Compare with PCA + ridge, seasonal naive and seasonal drift mathematical baselines.

Evaluate expanding-origin forecasts over horizons up to 20 quarters. Report MAE, RMSE and MAPE with sample counts; retain poor years. Designate the last eight target quarters for chronological holdout reporting, and distinguish sequential one-step refits from multi-step paths fixed at one origin. Test complete five-calendar-year forecasts where sufficient actuals exist. Explain dependence among overlapping tests and the lack of historical release vintages.

Separately evaluate all varying annual economic indicators retrospectively with PCA + MLP. Exclude constant metadata and duplicate exchange-rate columns; handle legitimate negative inventory changes and training-only missing-value imputation. Compare against persistence. Do not invent post-2021 annual indicators to drive the latest forecast.

Forecast the next five full calendar years after the quarterly cutoff. In the current file, observed GDP ends in 2026 Q3: predict 2026 Q4 separately, label the 2026 total as a partial-year estimate, then forecast all quarters of 2027-2031. Save quarterly paths and annual totals with explicit RM units and nominal growth rates. Keep final all-data model bundles separate from historical evaluation models.

Add reproducible residual-bootstrap scenario bands and label them as scenario spreads, not calibrated confidence intervals. Show model error at short and long horizons together; never convert PCA explained variance or MAPE into an accuracy claim.

Update the existing Streamlit app, README and implementation plan. Include views for the five-year forecast, historical comparisons, and data/PCA audit. Preserve the earlier annual model's artifacts as historical only, and prevent the current app from reading them. Test future-actual perturbations, training-only transformations, recursive lag arithmetic, unit conversions, duplicate-quarter rejection, annual aggregation and app execution. Run the model and checks, then report the five forecast values and actual measured limitations.
```
