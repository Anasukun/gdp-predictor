'use client';

import { useEffect, useState, type ReactNode } from 'react';
import {
  Area,
  Bar,
  CartesianGrid,
  Cell,
  ComposedChart,
  LabelList,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { DashboardData } from './data';

const views = [
  ['outlook', 'GDP Outlook'],
  ['scenarios', 'Scenario Explorer'],
  ['decision', 'AI Decision Support'],
  ['reliability', 'Model Reliability'],
  ['method', 'Data & Method'],
] as const;
type View = (typeof views)[number][0];
const colors = {
  real: '#087b68',
  forecast: '#245bcb',
  estimate: '#a66010',
  scenario: '#a66010',
};
const number = (value: number, digits = 1) =>
  value.toLocaleString('en-MY', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
const signed = (value: number, digits = 1) =>
  `${value > 0 ? '+' : ''}${number(value, digits)}`;
const pct = (value: number) => `${number(value)}%`;
const statusName = (status: string) =>
  ({
    recorded: 'Recorded',
    'partial-year estimate': 'Partial-year estimate',
    forecast: 'Forecast',
  })[status] ?? status;
const dosmReal = 'https://open.dosm.gov.my/data-catalogue/gdp_gni_annual_real';
const dosmNominal = 'https://open.dosm.gov.my/data-catalogue/gdp_qtr_nominal';

function Download({ file, children }: { file: string; children: ReactNode }) {
  return (
    <a className="download" href={`/downloads/${file}`} download={file}>
      {children} <span aria-hidden="true">↓</span>
    </a>
  );
}

function DataTable({
  label,
  headings,
  rows,
}: {
  label: string;
  headings: string[];
  rows: ReactNode[][];
}) {
  return (
    <div className="table-wrap" tabIndex={0} role="region" aria-label={label}>
      <table aria-label={label}>
        <thead>
          <tr>
            {headings.map((item) => (
              <th scope="col" key={item}>
                {item}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {row.map((item, j) =>
                j === 0 ? (
                  <th scope="row" key={j}>
                    {item}
                  </th>
                ) : (
                  <td key={j}>{item}</td>
                ),
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Metric({
  label,
  children,
  tone,
}: {
  label: string;
  children: ReactNode;
  tone?: string;
}) {
  return (
    <div className={`metric ${tone ?? ''}`}>
      <span>{label}</span>
      <strong>{children}</strong>
    </div>
  );
}

function Key({ children, kind }: { children: ReactNode; kind: string }) {
  return (
    <span className="key">
      <i className={kind} aria-hidden="true" />
      {children}
    </span>
  );
}

function scenarioDownload(
  rows: {
    year: number;
    level: number;
    growth: number;
    scenario: number;
    adjusted: number;
    gap: number;
  }[],
  adjustment: number,
) {
  const lines = rows.map((row) =>
    [
      row.year,
      adjustment,
      row.growth,
      row.adjusted,
      row.level,
      row.scenario,
      row.gap,
    ].join(','),
  );
  return `data:text/csv;charset=utf-8,${encodeURIComponent(
    [
      'year,adjustment_percentage_points,baseline_nominal_growth_pct,scenario_nominal_growth_pct,baseline_gdp_rm_trillion,scenario_gdp_rm_trillion,gap_rm_billion',
      ...lines,
    ].join('\n'),
  )}`;
}

export default function Dashboard({ data }: { data: DashboardData }) {
  const [view, setView] = useState<View>('outlook');
  const [chart, setChart] = useState<'growth' | 'size' | 'capacity'>('growth');
  const [year, setYear] = useState(data.forecast[0].year);
  const [range, setRange] = useState(false);
  const [adjustment, setAdjustment] = useState(0);
  const [scenarioSize, setScenarioSize] = useState(false);
  useEffect(() => {
    function syncView() {
      const id = window.location.hash.slice(1);
      const match = views.find(([key]) => key === id);
      if (match || !id) setView(match?.[0] ?? 'outlook');
    }
    syncView();
    window.addEventListener('hashchange', syncView);
    return () => window.removeEventListener('hashchange', syncView);
  }, []);

  const end = data.forecast.at(-1)!;
  const yearFive = data.annualTest.find((row) => row.horizon === 5);
  const shortError = data.metrics.find(
    (row) => row.method === 'PCA + neural network',
  )!;
  const active = data.nominal.find((row) => row.year === year)!;
  const activeIndex = data.nominal.findIndex((row) => row.year === year);
  const previousYear = data.nominal[activeIndex - 1];
  const observed = data.nominal
    .filter((row) => row.status === 'recorded')
    .slice(-5);
  const outlook = [
    ...observed,
    ...data.nominal.filter((row) => row.status !== 'recorded'),
  ].map((row) => ({
    ...row,
    history: row.status === 'recorded' ? row.level : null,
    projection:
      row.status !== 'recorded' || row.year === observed.at(-1)?.year
        ? row.level
        : null,
    band: row.low === null ? null : [row.low, row.high],
  }));
  const capacityYears = [
    ...new Set([
      ...data.realGrowth.slice(-6).map((row) => row.year),
      ...data.bnm.observations.map((row) => row.year),
    ]),
  ].sort((a, b) => a - b);
  const capacity = capacityYears.map((item) => {
    const reference = data.bnm.observations.find((row) => row.year === item);
    return {
      year: item,
      real: data.realGrowth.find((row) => row.year === item)?.growth ?? null,
      estimate:
        reference?.kind === 'estimate' ? (reference.growth ?? null) : null,
      projection:
        reference?.kind === 'projection'
          ? [reference.low, reference.high]
          : null,
    };
  });
  let level = data.anchor.level;
  const scenario = data.forecast.map((row) => {
    const adjusted = row.growth + adjustment;
    level *= 1 + adjusted / 100;
    const scenarioLevel = adjustment === 0 ? row.level : level;
    return {
      ...row,
      adjusted,
      scenario: scenarioLevel,
      gap: (scenarioLevel - row.level) * 1000,
    };
  });
  const selected = scenario.find((row) => row.year === year) ?? scenario[0];
  const latestReal = data.realGrowth.at(-1)!;
  const latestEstimate = data.bnm.observations.find(
    (row) => row.year === latestReal.year && row.kind === 'estimate',
  );
  const bnmProjection = data.bnm.observations.find(
    (row) => row.kind === 'projection',
  );
  const signal =
    selected.adjusted < 0
      ? {
          title: 'Contraction in this scenario',
          question:
            'Is weakness visible across household spending and business investment?',
          checks:
            'Real household consumption, fixed investment and employment.',
        }
      : adjustment < 0
        ? {
            title: 'Growth below the forecast',
            question:
              'Is the slowdown coming from domestic demand or demand abroad?',
            checks: 'Real domestic demand, export volumes and new orders.',
          }
        : adjustment > 0
          ? {
              title: 'Growth above the forecast',
              question:
                'Could firms meet stronger demand without running into capacity pressures?',
              checks:
                'Inflation, manufacturing capacity and labour availability.',
            }
          : {
              title: 'Baseline growth',
              question: 'Are new releases moving in line with the forecast?',
              checks: 'Real GDP growth, GDP prices and employment.',
            };

  const yearPicker = (forecastOnly: boolean) => (
    <label className="year-picker">
      {forecastOnly ? 'Forecast year' : 'Year to explore'}
      <select
        value={forecastOnly ? selected.year : year}
        onChange={(event) => setYear(Number(event.target.value))}
      >
        {(forecastOnly ? data.forecast : outlook).map((row) => (
          <option key={row.year} value={row.year}>
            {row.year}
          </option>
        ))}
      </select>
    </label>
  );

  return (
    <>
      <a className="skip" href="#main-content">
        Skip to content
      </a>
      <header className="masthead">
        <div className="shell masthead-inner">
          <a className="brand" href="#outlook">
            <span aria-hidden="true" className="brand-mark">
              <i />
              <i />
              <i />
            </span>{' '}
            Malaysia GDP Explorer
          </a>
          <span className="cutoff">
            Quarterly data through {data.profile.cutoff.replace('Q', ' Q')}
          </span>
        </div>
      </header>
      <nav className="shell navigation" aria-label="Dashboard views">
        {views.map(([id, label]) => (
          <a
            href={`#${id}`}
            key={id}
            aria-current={view === id ? 'page' : undefined}
            onClick={() => setView(id)}
          >
            {label}
          </a>
        ))}
      </nav>
      <main className="shell main" id="main-content">
        {view === 'outlook' && (
          <>
            <section className="hero">
              <div>
                <p className="eyebrow">Malaysia · Economic outlook</p>
                <h1>Where could GDP go next?</h1>
                <p>
                  Follow Malaysia’s annual growth, see how large the economy
                  could become, and compare real growth with the country’s
                  estimated growth capacity.
                </p>
              </div>
              <div className="hero-stat">
                <span>{end.year} model forecast</span>
                <strong>
                  RM {number(end.level, 2)}
                  <small> trillion</small>
                </strong>
                <span>GDP at current prices</span>
              </div>
            </section>
            <section className="surface">
              <div className="panel-top">
                <div>
                  <h2>Malaysia’s GDP outlook</h2>
                  <p>Choose how you want to look at economic growth.</p>
                </div>
                {chart !== 'capacity' && yearPicker(false)}
              </div>
              <div className="segmented" role="group" aria-label="Chart view">
                <button
                  aria-pressed={chart === 'growth'}
                  onClick={() => setChart('growth')}
                >
                  Annual growth
                </button>
                <button
                  aria-pressed={chart === 'size'}
                  onClick={() => setChart('size')}
                >
                  Size of the economy
                </button>
                <button
                  aria-pressed={chart === 'capacity'}
                  onClick={() => setChart('capacity')}
                >
                  Growth capacity
                </button>
              </div>
              {chart === 'capacity' ? (
                <>
                  <h3>Real GDP growth and potential growth</h3>
                  <p className="explain">
                    Real GDP growth measures changes in production after
                    removing price effects. Potential growth is the pace the
                    economy can sustain given its workforce, capital and
                    productivity.
                  </p>
                  <div className="metrics">
                    <Metric
                      label={`${latestReal.year} recorded real growth`}
                      tone="mint"
                    >
                      {pct(latestReal.growth)}
                    </Metric>
                    {latestEstimate?.growth != null && (
                      <Metric
                        label={`${latestEstimate.year} BNM potential growth`}
                      >
                        {pct(latestEstimate.growth)}
                      </Metric>
                    )}
                    {bnmProjection?.low != null &&
                      bnmProjection.high != null && (
                        <Metric
                          label={`${bnmProjection.year} BNM projection`}
                          tone="amber"
                        >
                          {pct(bnmProjection.low)}–{pct(bnmProjection.high)}
                        </Metric>
                      )}
                  </div>
                  <div className="legend">
                    <Key kind="real">Recorded real GDP growth</Key>
                    <Key kind="potential">BNM potential growth estimate</Key>
                    <Key kind="estimate">BNM projection range</Key>
                  </div>
                  <div className="chart">
                    <ResponsiveContainer width="100%" height="100%">
                      <ComposedChart
                        data={capacity}
                        margin={{ top: 20, right: 20, bottom: 4, left: 0 }}
                        accessibilityLayer
                      >
                        <CartesianGrid vertical={false} stroke="#e3e9ee" />
                        <XAxis dataKey="year" tickMargin={10} />
                        <YAxis unit="%" width={46} />
                        <ReferenceLine y={0} stroke="#61758a" />
                        <Tooltip
                          formatter={(value) =>
                            Array.isArray(value)
                              ? `${pct(Number(value[0]))}–${pct(Number(value[1]))}`
                              : pct(Number(value))
                          }
                        />
                        <Bar
                          dataKey="projection"
                          name="BNM projection range"
                          fill="#f2bd6c"
                          stroke={colors.estimate}
                          strokeDasharray="4 3"
                          maxBarSize={24}
                          isAnimationActive={false}
                        />
                        <Line
                          type="linear"
                          dataKey="real"
                          name="Recorded real GDP growth"
                          stroke={colors.real}
                          strokeWidth={3}
                          dot={{ r: 5 }}
                          isAnimationActive={false}
                        />
                        <Line
                          dataKey="estimate"
                          name="BNM potential growth estimate"
                          stroke={colors.estimate}
                          strokeWidth={2}
                          strokeDasharray="5 4"
                          dot={{ r: 5 }}
                          isAnimationActive={false}
                        />
                      </ComposedChart>
                    </ResponsiveContainer>
                  </div>
                  <p className="note">
                    <strong>How to read it.</strong> Changes in growth rates
                    describe the pace of expansion. The output gap compares
                    levels of real GDP and potential output. BNM combines
                    several models to estimate potential output.
                  </p>
                  <details>
                    <summary>View growth capacity data</summary>
                    <DataTable
                      label="Real and potential annual growth"
                      headings={[
                        'Year',
                        'Recorded real GDP growth',
                        'BNM potential growth estimate',
                        'BNM potential growth projection',
                      ]}
                      rows={capacity.map((row) => [
                        row.year,
                        row.real === null ? '—' : pct(row.real),
                        row.estimate === null ? '—' : pct(row.estimate),
                        row.projection
                          ? row.projection.map((x) => pct(x!)).join('–')
                          : '—',
                      ])}
                    />
                  </details>
                  <div className="source-links">
                    <a href={dosmReal}>OpenDOSM annual real GDP</a>
                    <a href={data.bnm.source}>{data.bnm.publication}</a>
                  </div>
                </>
              ) : (
                <>
                  <div className="panel-top chart-title">
                    <div>
                      <h3>
                        {chart === 'growth'
                          ? 'Annual GDP growth (%)'
                          : 'GDP at current prices (RM trillion)'}
                      </h3>
                      <p>
                        {chart === 'growth'
                          ? 'Percentage change from the preceding year, including price changes.'
                          : 'The total value of goods and services produced in Malaysia.'}
                      </p>
                    </div>
                    {chart === 'size' && (
                      <label className="toggle">
                        <input
                          type="checkbox"
                          checked={range}
                          onChange={(event) => setRange(event.target.checked)}
                        />{' '}
                        Show model range
                      </label>
                    )}
                  </div>
                  <div className="legend">
                    <Key kind="real">Recorded</Key>
                    <Key kind="estimate">Partial-year estimate</Key>
                    <Key kind="forecast">Forecast</Key>
                    {chart === 'size' && range && (
                      <Key kind="range">Model scenario range</Key>
                    )}
                  </div>
                  <div className="chart">
                    <ResponsiveContainer width="100%" height="100%">
                      <ComposedChart
                        key={chart}
                        data={outlook}
                        margin={{ top: 22, right: 14, bottom: 4, left: 0 }}
                        accessibilityLayer
                      >
                        <defs>
                          <pattern
                            id="forecast-bars"
                            width="7"
                            height="7"
                            patternUnits="userSpaceOnUse"
                            patternTransform="rotate(45)"
                          >
                            <rect width="7" height="7" fill={colors.forecast} />
                            <path
                              d="M0 0 V7"
                              stroke="#7199eb"
                              strokeWidth="2"
                            />
                          </pattern>
                        </defs>
                        <CartesianGrid vertical={false} stroke="#e3e9ee" />
                        <XAxis dataKey="year" tickMargin={10} minTickGap={14} />
                        <YAxis
                          width={48}
                          unit={chart === 'growth' ? '%' : undefined}
                        />
                        <ReferenceLine y={0} stroke="#61758a" />
                        <ReferenceLine
                          x={year}
                          stroke="#637d9b"
                          strokeDasharray="3 4"
                        />
                        <Tooltip
                          formatter={(value) =>
                            chart === 'growth'
                              ? pct(Number(value))
                              : Array.isArray(value)
                                ? value
                                    .map((x) => number(Number(x), 2))
                                    .join('–')
                                : `RM ${number(Number(value), 2)} trillion`
                          }
                        />
                        {chart === 'growth' ? (
                          <Bar
                            name="GDP growth"
                            dataKey="growth"
                            maxBarSize={42}
                            radius={[4, 4, 0, 0]}
                            isAnimationActive={false}
                          >
                            {outlook.map((row) => (
                              <Cell
                                key={row.year}
                                fill={
                                  row.status === 'recorded'
                                    ? colors.real
                                    : row.status === 'forecast'
                                      ? 'url(#forecast-bars)'
                                      : '#f3c077'
                                }
                                stroke={
                                  row.status === 'partial-year estimate'
                                    ? colors.estimate
                                    : row.year === year
                                      ? '#10294b'
                                      : undefined
                                }
                                strokeWidth={row.year === year ? 2 : 1}
                                strokeDasharray={
                                  row.status === 'partial-year estimate'
                                    ? '4 2'
                                    : undefined
                                }
                              />
                            ))}
                            <LabelList
                              dataKey="growth"
                              position="top"
                              className="bar-label"
                              formatter={(v: unknown) =>
                                typeof v === 'number' ? pct(v) : ''
                              }
                            />
                          </Bar>
                        ) : (
                          <>
                            {range && (
                              <Area
                                dataKey="band"
                                name="Model scenario range"
                                fill="#dbe6fb"
                                stroke="none"
                                isAnimationActive={false}
                              />
                            )}
                            <Line
                              dataKey="history"
                              name="Recorded GDP"
                              stroke={colors.real}
                              strokeWidth={3}
                              dot={{ r: 4 }}
                              isAnimationActive={false}
                            />
                            <Line
                              dataKey="projection"
                              name="GDP estimate and forecast"
                              stroke={colors.forecast}
                              strokeWidth={3}
                              strokeDasharray="6 5"
                              dot={(props) => (
                                <circle
                                  key={props.payload.year}
                                  cx={props.cx}
                                  cy={props.cy}
                                  r={5}
                                  fill={
                                    props.payload.status ===
                                    'partial-year estimate'
                                      ? colors.estimate
                                      : colors.forecast
                                  }
                                />
                              )}
                              isAnimationActive={false}
                            />
                          </>
                        )}
                      </ComposedChart>
                    </ResponsiveContainer>
                  </div>
                  <p className="note" aria-live="polite">
                    <strong>
                      {active.year} · {statusName(active.status)}.
                    </strong>{' '}
                    GDP{' '}
                    {active.status === 'recorded' ? 'was' : 'is estimated at'}{' '}
                    RM {number(active.level, 2)} trillion
                    {active.growth !== null && previousYear
                      ? active.growth === 0
                        ? `, the same as ${previousYear.year}`
                        : `, ${pct(Math.abs(active.growth))} ${active.growth < 0 ? 'lower' : 'higher'} than ${previousYear.year}`
                      : ''}
                    .
                    {active.status === 'partial-year estimate' && data.bridge
                      ? ` It combines ${data.bridge.observed} recorded and ${data.bridge.predicted} forecast ${data.bridge.predicted === 1 ? 'quarter' : 'quarters'}.`
                      : ''}
                  </p>
                  {chart === 'size' && range && (
                    <p className="muted">
                      The shaded range spans the 10th to 90th percentiles of
                      model simulations. Coverage has not been calibrated.
                    </p>
                  )}
                  <details>
                    <summary>View annual GDP data</summary>
                    <DataTable
                      label="Annual GDP outlook"
                      headings={[
                        'Year',
                        'Status',
                        'GDP (RM trillion)',
                        'Annual growth',
                        ...(chart === 'size' && range
                          ? ['Model range (RM trillion)']
                          : []),
                      ]}
                      rows={outlook.map((row) => [
                        row.year,
                        statusName(row.status),
                        number(row.level, 3),
                        row.growth === null ? '—' : pct(row.growth),
                        ...(chart === 'size' && range
                          ? [
                              row.low === null
                                ? '—'
                                : `${number(row.low, 3)}–${number(row.high!, 3)}`,
                            ]
                          : []),
                      ])}
                    />
                  </details>
                  <Download file="pca_nn_annual_forecast.csv">
                    Download annual forecast
                  </Download>
                </>
              )}
            </section>
          </>
        )}

        {view === 'scenarios' && (
          <>
            <div className="heading">
              <p className="eyebrow">Compare assumptions</p>
              <h1>Explore a growth scenario</h1>
              <p>
                See what happens to GDP if annual growth is faster or slower
                than the model forecast.
              </p>
            </div>
            <section className="surface">
              <div className="panel-top">
                <div>
                  <h2>Change the growth assumption</h2>
                  <p>A change of +1 point turns 6% annual growth into 7%.</p>
                </div>
                {yearPicker(true)}
              </div>
              <div className="range-box">
                <label htmlFor="adjustment">
                  Annual growth adjustment{' '}
                  <output htmlFor="adjustment">
                    {signed(adjustment, 2)} percentage points
                  </output>
                </label>
                <input
                  id="adjustment"
                  type="range"
                  min={-5}
                  max={5}
                  step={0.25}
                  value={adjustment}
                  onChange={(event) =>
                    setAdjustment(Number(event.target.value))
                  }
                />
                <div className="range-labels" aria-hidden="true">
                  <span>−5 · Slower growth</span>
                  <span>0 · Baseline</span>
                  <span>+5 · Faster growth</span>
                </div>
                <button className="reset" onClick={() => setAdjustment(0)}>
                  Reset to baseline
                </button>
              </div>
              <div className="metrics" aria-live="polite">
                <Metric label={`${selected.year} scenario growth`} tone="amber">
                  {pct(selected.adjusted)}
                </Metric>
                <Metric label="Scenario GDP">
                  RM {number(selected.scenario, 2)}T
                </Metric>
                <Metric label="Difference from forecast" tone="mint">
                  RM {signed(selected.gap)}B
                </Metric>
              </div>
              <div
                className="segmented"
                role="group"
                aria-label="Scenario chart view"
              >
                <button
                  aria-pressed={!scenarioSize}
                  onClick={() => setScenarioSize(false)}
                >
                  Annual growth
                </button>
                <button
                  aria-pressed={scenarioSize}
                  onClick={() => setScenarioSize(true)}
                >
                  Size of the economy
                </button>
              </div>
              <h3>
                {scenarioSize
                  ? 'GDP at current prices (RM trillion)'
                  : 'Annual GDP growth (%)'}
              </h3>
              <div className="legend">
                <Key kind="forecast">Model baseline</Key>
                <Key kind="estimate">Your scenario</Key>
              </div>
              <div className="chart">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart
                    data={scenario}
                    margin={{ top: 15, right: 15, bottom: 4, left: 0 }}
                    accessibilityLayer
                  >
                    <CartesianGrid vertical={false} stroke="#e3e9ee" />
                    <XAxis dataKey="year" tickMargin={10} />
                    <YAxis width={48} unit={scenarioSize ? 'T' : '%'} />
                    <ReferenceLine y={0} stroke="#61758a" />
                    <ReferenceLine
                      x={selected.year}
                      stroke="#637d9b"
                      strokeDasharray="3 4"
                    />
                    <Tooltip
                      formatter={(value) =>
                        scenarioSize
                          ? `RM ${number(Number(value), 2)} trillion`
                          : pct(Number(value))
                      }
                    />
                    {scenarioSize ? (
                      <>
                        <Line
                          dataKey="level"
                          name="Model baseline"
                          stroke={colors.forecast}
                          strokeWidth={3}
                          isAnimationActive={false}
                        />
                        <Line
                          dataKey="scenario"
                          name="Your scenario"
                          stroke={colors.scenario}
                          strokeWidth={3}
                          strokeDasharray="6 5"
                          isAnimationActive={false}
                        />
                      </>
                    ) : (
                      <>
                        <Bar
                          dataKey="growth"
                          name="Model baseline"
                          fill={colors.forecast}
                          maxBarSize={32}
                          isAnimationActive={false}
                        />
                        <Bar
                          dataKey="adjusted"
                          name="Your scenario"
                          fill="#ffd391"
                          stroke={colors.scenario}
                          strokeDasharray="4 2"
                          maxBarSize={32}
                          isAnimationActive={false}
                        />
                      </>
                    )}
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
              <p className="note">
                The adjustment applies to every forecast year and compounds from
                the {data.anchor.year} GDP{' '}
                {data.bridge ? 'estimate' : 'recorded total'}. It represents an
                assumption about growth. Specific policy effects require
                separate evidence.
              </p>
              <details>
                <summary>View scenario data</summary>
                <DataTable
                  label="GDP scenario comparison"
                  headings={[
                    'Year',
                    'Baseline growth',
                    'Scenario growth',
                    'Baseline GDP (RM trillion)',
                    'Scenario GDP (RM trillion)',
                    'GDP difference (RM billion)',
                  ]}
                  rows={scenario.map((row) => [
                    row.year,
                    pct(row.growth),
                    pct(row.adjusted),
                    number(row.level, 3),
                    number(row.scenario, 3),
                    signed(row.gap),
                  ])}
                />
              </details>
              <a
                className="download"
                href={scenarioDownload(scenario, adjustment)}
                download="malaysia-gdp-scenario.csv"
              >
                Download scenario <span aria-hidden="true">↓</span>
              </a>
            </section>
          </>
        )}

        {view === 'decision' && (
          <>
            <div className="heading">
              <p className="eyebrow">Evidence for discussion</p>
              <h1>AI Decision Support</h1>
              <p>
                Use scenario signals to identify which economic indicators to
                investigate before making a decision.
              </p>
            </div>
            <section className="surface">
              <div className="panel-top">
                <div>
                  <h2>
                    {selected.year} · {signal.title}
                  </h2>
                  <p>
                    Growth adjustment from Scenario Explorer:{' '}
                    {signed(adjustment, 2)} percentage points.
                  </p>
                </div>
                {yearPicker(true)}
              </div>
              <div className="metrics">
                <Metric label="Baseline nominal growth">
                  {pct(selected.growth)}
                </Metric>
                <Metric label="Scenario nominal growth" tone="amber">
                  {pct(selected.adjusted)}
                </Metric>
                <Metric label="GDP difference" tone="mint">
                  RM {signed(selected.gap)}B
                </Metric>
              </div>
              <div className="evidence">
                <div>
                  <h3>Question for your team</h3>
                  <p>{signal.question}</p>
                </div>
                <div>
                  <h3>Indicators to check</h3>
                  <p>{signal.checks}</p>
                </div>
              </div>
              <p className="note">
                These prompts apply rules to the AI forecast and your growth
                assumption. The inputs end at{' '}
                {data.profile.cutoff.replace('Q', ' Q')}. Average one-quarter
                test error was {number(shortError.error, 2)}% across{' '}
                {shortError.n} forecasts.
                {yearFive
                  ? ` The fifth-year error was ${number(yearFive.error, 2)}% in the single full five-year test.`
                  : ''}
              </p>
              <div className="source-links">
                <a href="#scenarios">Adjust the scenario</a>
                <a href="#reliability">Review model reliability</a>
              </div>
            </section>
          </>
        )}

        {view === 'reliability' && (
          <>
            <div className="heading">
              <p className="eyebrow">Historical testing</p>
              <h1>How reliable is the forecast?</h1>
              <p>
                Compare forecasts with what Malaysia actually recorded. Shorter
                and longer forecasts come from different historical tests.
              </p>
            </div>
            <section className="surface">
              <h2>One quarter ahead</h2>
              <p>
                Test window: {data.profile.holdoutStart} to{' '}
                {data.profile.holdoutEnd}. Lower errors are better.
              </p>
              <DataTable
                label="One-quarter forecast error"
                headings={[
                  'Method',
                  'Forecasts',
                  'Average absolute error (RM billion)',
                  'Average absolute percentage error',
                ]}
                rows={data.metrics.map((row) => [
                  row.method,
                  row.n,
                  number(row.mae, 2),
                  `${number(row.error, 2)}%`,
                ])}
              />
              <h2 className="spaced">Five-year historical test</h2>
              <p>
                The model used data through 2020 Q4 and forecast ahead without
                seeing later GDP values. This is the single complete five-year
                test window in the data.
              </p>
              <div className="legend">
                <Key kind="real">Recorded GDP</Key>
                <Key kind="forecast">Historical forecast</Key>
              </div>
              <div className="chart">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart
                    data={data.annualTest}
                    margin={{ top: 14, right: 15, bottom: 0, left: 0 }}
                    accessibilityLayer
                  >
                    <CartesianGrid vertical={false} stroke="#e3e9ee" />
                    <XAxis dataKey="year" tickMargin={10} />
                    <YAxis width={48} unit="T" domain={[0, 'auto']} />
                    <Tooltip
                      formatter={(value) =>
                        `RM ${number(Number(value), 2)} trillion`
                      }
                    />
                    <Line
                      dataKey="actual"
                      name="Recorded GDP"
                      stroke={colors.real}
                      strokeWidth={3}
                      isAnimationActive={false}
                    />
                    <Line
                      dataKey="forecast"
                      name="Historical forecast"
                      stroke={colors.forecast}
                      strokeWidth={3}
                      strokeDasharray="6 5"
                      isAnimationActive={false}
                    />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
              <DataTable
                label="Five-year forecast error"
                headings={[
                  'Year',
                  'Years ahead',
                  'Recorded GDP (RM trillion)',
                  'Forecast GDP (RM trillion)',
                  'Absolute error (%)',
                ]}
                rows={data.annualTest.map((row) => [
                  row.year,
                  row.horizon,
                  number(row.actual, 3),
                  number(row.forecast, 3),
                  pct(row.error),
                ])}
              />
              <div className="source-links">
                <Download file="pca_nn_backtest.csv">
                  Download all backtests
                </Download>
                <Download file="pca_nn_metrics.csv">
                  Download errors by horizon
                </Download>
              </div>
            </section>
          </>
        )}

        {view === 'method' && (
          <>
            <div className="heading">
              <p className="eyebrow">Sources and definitions</p>
              <h1>Where the numbers come from</h1>
              <p>
                Malaysia’s recorded GDP, growth-capacity estimates, and the
                method behind the five-year forecast.
              </p>
            </div>
            <section className="surface">
              <h2>Data sources</h2>
              <ul>
                <li>
                  <a href={dosmNominal}>
                    OpenDOSM quarterly GDP at current prices
                  </a>{' '}
                  · {data.profile.start} to {data.profile.cutoff}.{' '}
                  {data.profile.verified
                    ? 'The local snapshot matched the official file when checked.'
                    : 'Check the source for revisions.'}
                </li>
                <li>
                  <a href={dosmReal}>OpenDOSM annual real GDP</a> · measured at
                  constant 2015 prices.
                </li>
                <li>
                  <a href={data.bnm.source}>{data.bnm.publication}</a> ·
                  potential growth estimates and projection.
                </li>
              </ul>
              <h2 className="spaced">How the model works</h2>
              <p>
                The model uses {data.profile.quarters} quarterly GDP
                observations. It combines related growth inputs into{' '}
                {data.profile.components} summary measures using principal
                component analysis (PCA), then predicts the next quarter with a
                neural network. The annual forecast adds up the quarters.
              </p>
              <p>
                PCA retains {number(data.profile.explained, 2)}% of the
                variation in the model’s inputs. Historical tests measure
                forecast error. Revisions to source data can change results.
              </p>
              <details>
                <summary>Quarterly chart and data</summary>
                <h3 className="spaced">
                  Quarterly GDP at current prices (RM billion)
                </h3>
                <div className="legend">
                  <Key kind="real">Recorded GDP</Key>
                  <Key kind="forecast">Forecast</Key>
                </div>
                <div className="chart">
                  <ResponsiveContainer width="100%" height="100%">
                    <ComposedChart
                      data={data.quarterly.map((row, i) => ({
                        ...row,
                        recorded: row.status === 'Recorded' ? row.level : null,
                        forecast:
                          row.status === 'Forecast' ||
                          data.quarterly[i + 1]?.status === 'Forecast'
                            ? row.level
                            : null,
                      }))}
                      margin={{ top: 14, right: 15, bottom: 0, left: 0 }}
                      accessibilityLayer
                    >
                      <CartesianGrid vertical={false} stroke="#e3e9ee" />
                      <XAxis dataKey="quarter" minTickGap={28} />
                      <YAxis width={48} />
                      <Tooltip
                        formatter={(value) =>
                          `RM ${number(Number(value), 2)} billion`
                        }
                      />
                      <Line
                        dataKey="recorded"
                        name="Recorded GDP"
                        stroke={colors.real}
                        strokeWidth={2}
                        dot={false}
                        isAnimationActive={false}
                      />
                      <Line
                        dataKey="forecast"
                        name="Forecast"
                        stroke={colors.forecast}
                        strokeWidth={2}
                        strokeDasharray="6 5"
                        dot={false}
                        isAnimationActive={false}
                      />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
                <DataTable
                  label="Quarterly GDP"
                  headings={['Quarter', 'Status', 'GDP (RM billion)']}
                  rows={data.quarterly.map((row) => [
                    row.quarter,
                    row.status,
                    number(row.level, 2),
                  ])}
                />
                <div className="source-links">
                  <Download file="pca_nn_quarterly_actuals.csv">
                    Download recorded quarters
                  </Download>
                  <Download file="pca_nn_quarterly_forecast.csv">
                    Download quarterly forecast
                  </Download>
                </div>
              </details>
              <details>
                <summary>Annual source checks</summary>
                <p>
                  The older annual dataset stays separate from the quarterly
                  model. Its exchange-rate conversion reconciled with the
                  overlapping official RM totals within{' '}
                  {number(data.profile.reconciliation, 3)}%. In the separate
                  annual test, average percentage errors were{' '}
                  {number(data.annualIndicators.modelError, 2)}% for the model
                  and {number(data.annualIndicators.baselineError, 2)}% for
                  repeating the last value.
                </p>
              </details>
              <div className="source-links">
                <Download file="dosm_annual_real_gdp.csv">
                  Download real GDP snapshot
                </Download>
                <Download file="bnm_potential_growth.json">
                  Download BNM references
                </Download>
                <Download file="annual_indicator_audit.csv">
                  Download annual data audit
                </Download>
                <Download file="pca_nn_loadings.csv">
                  Download PCA loadings
                </Download>
                <Download file="source_reconciliation.csv">
                  Download source reconciliation
                </Download>
              </div>
            </section>
          </>
        )}
      </main>
      <footer className="shell footer">
        <span>Malaysia GDP Explorer</span>
        <span>
          Sources: <a href={dosmNominal}>OpenDOSM</a> and{' '}
          <a href={data.bnm.source}>Bank Negara Malaysia</a>
        </span>
      </footer>
    </>
  );
}
