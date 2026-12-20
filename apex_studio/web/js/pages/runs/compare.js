import { api } from '../../core/api.js';
import { h } from '../../core/dom.js';
import { lapLabel } from '../../core/format.js';
import { trackReady } from '../../core/store.js';
import { lapDots } from '../../charts/bars.js';
import { lineChart } from '../../charts/chart.js';
import { SERIES_LIMIT } from '../../charts/colors.js';
import { syncCursor } from '../../charts/sync.js';
import { card } from '../../ui/primitives.js';
import { table } from '../../ui/table.js';
import { delta, deltaTone, link, loadInto, outcomeBadge, runApi, runHref, unavailable, withUnit } from './common.js';
import { bestLap, fromLapStart } from './series.js';

function comparisonTable(runs) {
  const metrics = [
    ['Outcome', (run) => run.outcome.kind, outcomeBadge],
    ['Best lap', (run) => run.best_lap_s, 's'],
    ['Mean scored lap', (run) => run.mean_scored_lap_s, 's'],
    ['Reference lap', (run) => run.reference.lap_time_s, 's'],
    ['Scored laps', (run) => run.scored_laps, 'laps'],
    ['Gate p95', (run) => run.report?.gate_ms.p95, 'ms'],
    ['Cross-track RMSE', (run) => run.report?.controller_tracking.cross_track_rmse_m, 'm'],
    ['Speed RMSE', (run) => run.report?.controller_tracking.speed_error_rmse_mps, 'm/s'],
  ];
  return table({ sort: false, rows: metrics.map(([label, extract, unit]) => ({ label, extract, unit })),
    columns: [{ key: 'label', label: 'Metric' }, ...runs.map((run, index) => ({
      key: run.id, label: run.id, render: (_, { extract, unit }) => {
        const value = extract(run), base = extract(runs[0]), change = value - base;
        if (typeof unit === 'function') return unit(value);
        return h('span', { class: 'compare-reading' }, withUnit(value, unit, unit === 'laps' ? 0 : 3),
          index && Number.isFinite(base) && Number.isFinite(value)
            ? h('span', { class: 'run-delta mono', dataset: { tone: unit === 'laps' ? 'neutral' : deltaTone(change) } },
              `Δ ${delta(change, unit === 'laps' ? 0 : 3)} ${unit}`) : null);
      },
    }))],
  });
}

async function overlays(runs, signal) {
  const results = await Promise.all(runs.map(async (run, color) => {
    const lap = bestLap(run.laps);
    if (!lap || !run.analysis.cycles) return null;
    const data = await api.get(runApi(run.id, '/series', {
      lap, x: 'progress_m', max_points: 2000, cols: 'u_mps,e_y_m',
    }), { signal });
    const trace = data.laps[0];
    return trace?.x.some(Number.isFinite) ? {
      name: run.id, color, group: lapLabel(lap),
      x: fromLapStart(trace.x), values: trace.values,
    } : null;
  }));
  return results.filter(Boolean);
}

export default function compare({ query, signal, setTitle }) {
  setTitle('Compare runs');
  const ids = [...new Set((query.get('ids') ?? '').split(',').filter((id) => /^[\w-]{1,64}$/.test(id)))];
  const host = h('div', { class: 'run-stack' });
  if (ids.length < 2 || ids.length > SERIES_LIMIT) {
    return card({ body: unavailable('Choose runs to compare', 'Select between 2 and 8 runs from the Runs table.', link('Open Runs', '#/runs')) });
  }
  trackReady(signal, loadInto(host, Promise.all(ids.map((id) => api.get(runApi(id), { signal }))), (runs) => {
    const charts = h('div', { class: 'run-stack' });
    const ready = loadInto(charts, overlays(runs, signal), (samples) => {
      if (!samples.length) return card({ body: unavailable('No analyzed scored laps', 'Analyze a completed run to compare its best lap.') });
      const options = { xLabel: 'Distance from lap start (m)', signal };
      const plots = [
        lineChart({ ...options, title: 'Best-lap speed', unit: 'm/s', series: samples.map((row) => ({ ...row, y: row.values.u_mps })) }),
        lineChart({ ...options, title: 'Best-lap cross-track error', unit: 'm', series: samples.map((row) => ({ ...row, y: row.values.e_y_m })),
          bands: [{ from: -0.05, to: 0.05 }] }),
      ];
      const remove = syncCursor(plots);
      signal.addEventListener('abort', remove, { once: true });
      return h('div', { class: 'run-stack' }, plots.map(({ el }) => el));
    }, signal, 'Comparison series unavailable');
    const element = h('div', { class: 'run-stack' }, h('header', { class: 'run-page-heading' },
      h('a', { href: '#/runs', class: 'run-back' }, '‹ All runs'),
      h('h1', null, 'Compare runs'), h('div', { class: 'run-actions' }, runs.map((run) => link(run.id, runHref(run.id))))),
    card({ title: 'Run metrics', subtitle: `Deltas relative to ${runs[0].id}`, body: comparisonTable(runs) }),
    lapDots(runs, signal).el, charts);
    element.ready = ready;
    return element;
  }, signal, 'Comparison unavailable'));
  return host;
}
