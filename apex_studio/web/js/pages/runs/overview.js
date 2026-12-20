import { api } from '../../core/api.js';
import { h } from '../../core/dom.js';
import { lapLabel } from '../../core/format.js';
import { lapBars } from '../../charts/bars.js';
import { nearestIndex } from '../../charts/decimate.js';
import { categories } from '../../charts/strip.js';
import { mapView } from '../../map/mapview.js';
import { card, kpi } from '../../ui/primitives.js';
import { table } from '../../ui/table.js';
import { delta, deltaTone, facts, fixed, loadInto, referenceData, referenceDelta, referenceLayer,
  runApi, short, unavailable, withUnit } from './common.js';
import { bestLap, statusBreakdown } from './series.js';

function statuses(counts) {
  const { entries, share } = statusBreakdown(counts);
  if (!entries.length) return '—';
  const rows = entries.map(([name, count]) => `${name} · ${count}`);
  return h('details', { class: 'lap-status', title: rows.join('\n') },
    h('summary', null, `${entries[0][0]} · ${fixed(share, 1)}%`),
    h('ul', { 'aria-label': 'Status breakdown' }, rows.map((row) => h('li', null, row))));
}

function statusMix(counts) {
  const names = categories(Object.keys(counts));
  const totals = new Map(names.map((name) => [name, 0]));
  for (const [name, count] of Object.entries(counts)) {
    const key = totals.has(name) ? name : 'Other';
    totals.set(key, totals.get(key) + count);
  }
  const total = [...totals.values()].reduce((sum, count) => sum + count, 0);
  return h('div', { class: 'status-mix' },
    h('div', { class: 'status-mix-bar', role: 'img', 'aria-label': 'Controller status proportions' },
      names.map((name, i) => h('span', { title: `${name} · ${totals.get(name)} cycles`,
        style: { background: `var(--s${i + 1})`, flexGrow: totals.get(name) } }))),
    h('ul', { class: 'status-mix-legend' }, names.map((name, i) => h('li', null,
      h('i', { style: { background: `var(--s${i + 1})` } }), h('span', null, name),
      h('span', { class: 'mono' }, `${totals.get(name)} · ${fixed(100 * totals.get(name) / total, 1)}%`)))));
}

function lapTable(laps) {
  const col = (key, label, unit) => ({ key, label, numeric: true, render: (v) => withUnit(v, unit) });
  return table({ rows: laps, sort: false, columns: [
    { key: 'lap', label: 'Lap', render: (value) => lapLabel(value) },
    col('time_s', 'Lap time', 's'), col('cross_track_rmse_m', 'Cross-track RMSE', 'm'),
    col('cross_track_max_abs_m', 'Max |eʏ|', 'm'), col('heading_rmse_rad', 'Heading RMSE', 'rad'),
    col('speed_error_rmse_mps', 'Speed RMSE', 'm/s'), { key: 'diagnostic_cycles', label: 'Cycles', numeric: true },
    ...[['p50', 'p50'], ['p95', 'p95'], ['max', 'max']].map(([key, text]) =>
      ({ key, label: `Gate ${text}`, render: (_, lap) => withUnit(lap.callback_to_gate_ms?.[key], 'ms') })),
    { key: 'status_counts', label: 'Status', render: statuses },
  ], empty: unavailable('No completed laps', 'Lap timing appears when the vehicle completes a lap.') });
}

export function overview(run, signal) {
  const ref = run.reference.lap_time_s, change = referenceDelta(run);
  const gate = run.report?.gate_ms.p95;
  const failures = run.fault && run.outcome.kind !== 'collision' ? 1 : 0;
  const metrics = [
    { label: 'Best lap', value: fixed(run.best_lap_s), unit: 's' },
    { label: 'Mean scored lap', value: fixed(run.mean_scored_lap_s), unit: 's',
      hint: Number.isFinite(run.std_scored_lap_s) ? `± ${fixed(run.std_scored_lap_s)} s` : null },
    { label: 'Reference lap', value: fixed(ref), unit: 's', hint: run.reference.name },
    { label: 'Δ vs reference', value: delta(change), unit: 's', tone: deltaTone(change) },
    { label: 'Scored laps', value: `${run.scored_laps} / ${run.target_laps == null ? '—' : Math.max(0, run.target_laps - 1)}` },
    { label: 'Collisions / Failures', value: `${run.collisions ?? '—'} / ${failures}`, tone: run.collisions || failures ? 'bad' : 'neutral' },
    { label: 'Gate p95', value: fixed(gate, 2), unit: 'ms', hint: '22 ms budget',
      tone: Number.isFinite(gate) ? gate >= 22 ? 'bad' : 'ok' : 'neutral' },
  ];
  const stats = h('div', { class: 'run-lap-table' });
  const pendingLaps = loadInto(stats, api.get(runApi(run.id, '/laps'), { signal }), (data) => lapTable(data.laps), signal, 'Laps unavailable');
  const mapHost = h('div');
  const progress = run.fault?.progress_m;
  const addMap = Number.isFinite(progress) && run.reference.id;
  const pendingMap = addMap ? loadInto(mapHost, referenceData(run, signal), ({ map, line }) => {
    if (!line) return unavailable('Reference unavailable', 'The raceline used in this run is required to locate the failure.');
    const at = nearestIndex(line.s, ((progress % line.length_m) + line.length_m) % line.length_m);
    return mapView({ map, signal, layers: [referenceLayer(line)],
      markers: [{ x: line.x[at], y: line.y[at], kind: 'failure', label: 'Failure' }] }).el;
  }, signal) : null;
  const outcome = card({ title: 'Outcome', body: h('div', { class: 'run-stack' },
    h('p', { class: 'run-outcome-text' }, run.fault?.reason || run.outcome.text || (run.source === 'imported' ? 'Imported bag recording.' : 'No final outcome is recorded.')),
    Number.isFinite(progress) ? facts([['Progress at fault', withUnit(progress, 'm', 2)]]) : null,
    addMap ? mapHost : null) });
  const fileNames = new Set(run.files.map((file) => file.name));
  const configs = run.configs.map(({ name, path, sha256 }) =>
    [name === 'mpc' ? 'MPC profile' : name, h('span', null, path ?? '—', ' · ', h('code', { title: sha256 }, short(sha256)))]);
  const config = card({ title: 'Configuration', body: h('div', { class: 'run-stack' },
    facts([['Commit', h('span', null, short(run.commit.sha), run.commit.branch ? ` · ${run.commit.branch}` : '',
      run.commit.dirty ? ' · Dirty checkout' : '')],
    ['Controller image', h('code', { title: run.images.controller }, short(run.images.controller))],
    ['Simulator image', h('code', { title: run.images.simulator }, short(run.images.simulator))],
    ...configs, ['Power profile', run.cpu.power_profile],
    ['Unity mode', run.unity_mode], ['Trajectory', run.reference.path ? h('span', null, run.reference.path, ' · ',
      h('code', { title: run.reference.sha256 }, short(run.reference.sha256))) : null]]),
    run.cpu.isolation ? h('details', null, h('summary', null, 'CPU isolation'), h('pre', { class: 'run-code' }, run.cpu.isolation)) : null,
    fileNames.has('latency_profile.json') ? h('details', null, h('summary', null, 'Latency profile'),
      h('pre', { class: 'run-code' }, JSON.stringify(run.latency_profile, null, 2))) : null) });
  const counts = run.report?.status_counts;
  const tracking = run.report?.controller_tracking;
  const rollout = run.report?.rollout;
  const element = h('div', { class: 'run-stack' },
    h('div', { class: 'run-kpis' }, metrics.map(kpi)),
    h('div', { class: 'run-two' }, lapBars({ laps: run.laps, reference: ref, best: bestLap(run.laps), signal }).el, outcome),
    card({ title: 'Lap detail', body: stats }),
    h('div', { class: 'run-two' }, config, h('div', { class: 'run-stack' },
      card({ title: 'Status mix', body: Object.keys(counts ?? {}).length ? statusMix(counts)
        : unavailable('No controller status data', 'Analyze the recording to see the cycle distribution.') }),
      tracking && Object.keys(tracking).length ? card({ title: 'Controller tracking', body: facts([
        ['Cross-track RMSE', withUnit(tracking.cross_track_rmse_m, 'm')],
        ['Heading RMSE', withUnit(tracking.heading_rmse_rad, 'rad')],
        ['Speed RMSE', withUnit(tracking.speed_error_rmse_mps, 'm/s')],
        ['Rollout endpoint RMSE', withUnit(rollout?.endpoint_rmse_m, 'm')],
      ]) }) : null)));
  element.ready = Promise.all([pendingLaps, pendingMap]);
  return element;
}
