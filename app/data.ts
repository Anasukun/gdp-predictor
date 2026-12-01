import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import Papa from 'papaparse';
import bnm from '../data/bnm_potential_growth.json';

function read(path: string) {
  try {
    return readFileSync(join(process.cwd(), path), 'utf8');
  } catch {
    const command = path.startsWith('data/')
      ? 'npm run refresh:real-gdp'
      : 'python src/pca_nn.py';
    throw new Error(
      `Cannot read ${path}. Restore the committed file or run ${command}.`,
    );
  }
}

type CsvRow = Record<string, string>;
function recovery(path: string) {
  return path.startsWith('data/')
    ? 'npm run refresh:real-gdp'
    : 'python src/pca_nn.py';
}

function csv(path: string, numeric: string[], labels: string[] = []) {
  const parsed = Papa.parse<CsvRow>(read(path), {
    header: true,
    skipEmptyLines: 'greedy',
  });
  if (
    parsed.errors.length ||
    !parsed.data.length ||
    [...numeric, ...labels].some((key) => !parsed.meta.fields?.includes(key)) ||
    parsed.data.some(
      (row) =>
        numeric.some(
          (key) => !row[key]?.trim() || !Number.isFinite(Number(row[key])),
        ) || labels.some((key) => !row[key]?.trim()),
    )
  ) {
    throw new Error(
      `Invalid records in ${path}. Restore the committed file or run ${recovery(path)}.`,
    );
  }
  return parsed.data;
}

function consecutive(years: number[], source: string) {
  if (
    years.some(
      (year, i) =>
        !Number.isInteger(year) || (i > 0 && year !== years[i - 1] + 1),
    )
  ) {
    throw new Error(
      `${source} must contain consecutive years in order. Restore it or run ${recovery(source)}.`,
    );
  }
}

export const downloadable = [
  'pca_nn_annual_forecast.csv',
  'pca_nn_backtest.csv',
  'pca_nn_metrics.csv',
  'pca_nn_annual_backtest.csv',
  'annual_indicator_audit.csv',
  'source_reconciliation.csv',
  'pca_nn_loadings.csv',
  'pca_nn_quarterly_actuals.csv',
  'pca_nn_quarterly_forecast.csv',
  'dosm_annual_real_gdp.csv',
  'bnm_potential_growth.json',
] as const;

export function download(file: string) {
  return read(
    `${file.startsWith('dosm_') || file.startsWith('bnm_') ? 'data' : 'outputs'}/${file}`,
  );
}

export function loadDashboard() {
  const actualFile = 'outputs/pca_nn_annual_actuals.csv';
  const forecastFile = 'outputs/pca_nn_annual_forecast.csv';
  const realFile = 'data/dosm_annual_real_gdp.csv';
  const actual = csv(actualFile, ['year', 'gdp_rm_million']).map((row) => ({
    year: Number(row.year),
    level: Number(row.gdp_rm_million) / 1e6,
  }));
  const projected = csv(
    forecastFile,
    [
      'forecast_year',
      'predicted_gdp_rm_trillion',
      'pct_change',
      'scenario_p10_rm_million',
      'scenario_p90_rm_million',
      'observed_quarters',
      'predicted_quarters',
    ],
    ['status'],
  ).map((row) => ({
    year: Number(row.forecast_year),
    level: Number(row.predicted_gdp_rm_trillion),
    growth: Number(row.pct_change),
    low: Number(row.scenario_p10_rm_million) / 1e6,
    high: Number(row.scenario_p90_rm_million) / 1e6,
    status: row.status,
    observed: Number(row.observed_quarters),
    predicted: Number(row.predicted_quarters),
  }));
  consecutive(
    actual.map((row) => row.year),
    actualFile,
  );
  consecutive(
    [actual.at(-1)!.year, ...projected.map((row) => row.year)],
    forecastFile,
  );
  const forecast = projected.filter((row) => row.status === 'forecast');
  const bridge = projected.find(
    (row) => row.status === 'partial-year estimate',
  );
  if (
    forecast.length !== 5 ||
    projected.length > 6 ||
    projected.some(
      (row, i) =>
        row.level <= 0 ||
        row.low <= 0 ||
        row.low > row.high ||
        row.observed + row.predicted !== 4 ||
        (row.status === 'forecast'
          ? row.observed !== 0 || row.predicted !== 4
          : row.status !== 'partial-year estimate' ||
            i !== 0 ||
            ![1, 2, 3].includes(row.observed)),
    ) ||
    actual.some((row) => row.level <= 0) ||
    projected.some((row, i) => {
      const prior = i ? projected[i - 1].level : actual.at(-1)!.level;
      return Math.abs((row.level / prior - 1) * 100 - row.growth) > 1e-6;
    })
  ) {
    throw new Error(
      `Unexpected annual values in ${forecastFile} or ${actualFile}. Run python src/pca_nn.py.`,
    );
  }
  const nominal = [
    ...actual.map((row, i) => ({
      ...row,
      growth: i ? (row.level / actual[i - 1].level - 1) * 100 : null,
      status: 'recorded',
      low: null,
      high: null,
    })),
    ...projected,
  ];
  const real = csv(realFile, ['year', 'gdp_rm_million_2015_prices']).map(
    (row) => ({
      year: Number(row.year),
      level: Number(row.gdp_rm_million_2015_prices),
    }),
  );
  consecutive(
    real.map((row) => row.year),
    realFile,
  );
  if (real.length < 2 || real.some((row) => row.level <= 0)) {
    throw new Error(
      `Invalid GDP levels in ${realFile}. Restore it or run ${recovery(realFile)}.`,
    );
  }
  const realGrowth = real
    .slice(1)
    .map((row, i) => ({
      year: row.year,
      growth: (row.level / real[i].level - 1) * 100,
    }));
  const metrics = csv(
    'outputs/pca_nn_metrics.csv',
    ['horizon', 'n', 'mae_rm_million', 'mape_pct'],
    ['partition', 'method'],
  )
    .filter((row) => row.partition === 'holdout' && Number(row.horizon) === 1)
    .map((row) => ({
      method: row.method,
      n: Number(row.n),
      mae: Number(row.mae_rm_million) / 1000,
      error: Number(row.mape_pct),
    }));
  const annualTest = csv(
    'outputs/pca_nn_annual_backtest.csv',
    [
      'target_year',
      'horizon_years',
      'actual_rm_million',
      'prediction_rm_million',
      'ape_pct',
    ],
    ['method', 'origin'],
  )
    .filter(
      (row) => row.method === 'PCA + neural network' && row.origin === '2020Q4',
    )
    .map((row) => ({
      year: Number(row.target_year),
      horizon: Number(row.horizon_years),
      actual: Number(row.actual_rm_million) / 1e6,
      forecast: Number(row.prediction_rm_million) / 1e6,
      error: Number(row.ape_pct),
    }));
  const quarterlyActual = csv(
    'outputs/pca_nn_quarterly_actuals.csv',
    ['gdp_rm_million'],
    ['quarter'],
  ).map((row) => ({
    quarter: row.quarter,
    level: Number(row.gdp_rm_million) / 1000,
    status: 'Recorded',
  }));
  const quarterlyForecast = csv(
    'outputs/pca_nn_quarterly_forecast.csv',
    ['prediction_rm_million'],
    ['quarter'],
  ).map((row) => ({
    quarter: row.quarter,
    level: Number(row.prediction_rm_million) / 1000,
    status: 'Forecast',
  }));
  const annualIndicators = csv(
    'outputs/annual_pca_nn_backtest.csv',
    [
      'actual_source_units',
      'persistence_source_units',
      'ape_pct',
      'target_year',
    ],
    ['partition'],
  ).filter((row) => row.partition === 'holdout');
  const profile = JSON.parse(read('outputs/data_evaluation.json'));
  if (
    typeof profile.quarterly_cutoff !== 'string' ||
    !metrics.some((row) => row.method === 'PCA + neural network') ||
    !annualTest.length ||
    !annualIndicators.length ||
    !Array.isArray(profile.pca_explained_variance) ||
    !profile.pca_explained_variance.every(Number.isFinite)
  ) {
    throw new Error(
      'Incomplete model evaluation data in outputs/. Run python src/pca_nn.py.',
    );
  }
  return {
    nominal,
    forecast,
    bridge: bridge ?? null,
    anchor: {
      level: (bridge ?? actual.at(-1)!).level,
      year: (bridge ?? actual.at(-1)!).year,
    },
    realGrowth,
    bnm,
    metrics,
    annualTest,
    quarterly: [...quarterlyActual, ...quarterlyForecast],
    annualIndicators: {
      modelError:
        annualIndicators.reduce((sum, row) => sum + Number(row.ape_pct), 0) /
        annualIndicators.length,
      baselineError:
        annualIndicators.reduce(
          (sum, row) =>
            sum +
            100 *
              Math.abs(
                Number(row.persistence_source_units) /
                  Number(row.actual_source_units) -
                  1,
              ),
          0,
        ) / annualIndicators.length,
    },
    profile: {
      cutoff: profile.quarterly_cutoff as string,
      start: profile.quarterly_start as string,
      holdoutStart: profile.holdout_start as string,
      holdoutEnd: profile.holdout_end as string,
      quarters: Number(profile.absolute_quarters),
      components: Number(profile.pca_components),
      explained:
        (profile.pca_explained_variance as number[]).reduce(
          (sum, value) => sum + value,
          0,
        ) * 100,
      verified:
        profile.official_csv_verification?.status === 'checked' &&
        profile.official_csv_verification.matched_rows ===
          profile.quarterly_rows &&
        profile.official_csv_verification.max_value_difference === 0,
      reconciliation: Number(profile.currency_reconciliation_max_abs_pct),
    },
  };
}

export type DashboardData = ReturnType<typeof loadDashboard>;
