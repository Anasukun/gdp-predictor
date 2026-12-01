import { writeFile } from 'node:fs/promises';
import Papa from 'papaparse';

const url = 'https://storage.dosm.gov.my/gdp/gdp_gni_annual_real.csv';
const response = await fetch(url, { signal: AbortSignal.timeout(20000) });
if (!response.ok) throw new Error(`OpenDOSM returned HTTP ${response.status}`);
const { data, errors } = Papa.parse(await response.text(), {
  header: true,
  skipEmptyLines: true,
});
const rows = data
  .filter((row) => row.series === 'abs')
  .sort((a, b) => a.date.localeCompare(b.date));
if (
  errors.length ||
  rows.length < 2 ||
  rows.some(
    (row, i) =>
      !/^\d{4}-01-01$/.test(row.date) ||
      !Number.isFinite(Number(row.gdp)) ||
      Number(row.gdp) <= 0 ||
      (i > 0 &&
        Number(row.date.slice(0, 4)) !==
          Number(rows[i - 1].date.slice(0, 4)) + 1),
  )
)
  throw new Error(
    'Unexpected OpenDOSM real GDP data. Existing snapshot was preserved.',
  );
await writeFile(
  new URL('../data/dosm_annual_real_gdp.csv', import.meta.url),
  'year,gdp_rm_million_2015_prices\n' +
    rows.map((row) => `${row.date.slice(0, 4)},${row.gdp}`).join('\n') +
    '\n',
);
console.log(
  `Saved ${rows.length} annual GDP values through ${rows.at(-1).date.slice(0, 4)}.`,
);
