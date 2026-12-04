import { api } from '../../core/api.js';
import { h } from '../../core/dom.js';
import { lineChart } from '../../charts/chart.js';
import { SERIES_LIMIT } from '../../charts/colors.js';
import { histogram } from '../../charts/histogram.js';
import { extent } from '../../charts/scale.js';
import { heatStrip, statusStrip } from '../../charts/strip.js';
import { syncCursor } from '../../charts/sync.js';
import { mapView } from '../../map/mapview.js';
import { button } from '../../ui/button.js';
import { card } from '../../ui/card.js';
import { switch as toggle } from '../../ui/form.js';
import { lapChoices, loadInto, pills, referenceData, referenceLayer, runApi, selectField, unavailable } from './common.js';
import { lapOverlay, startupCeiling, startupCycle } from './series.js';

const drivingCharts = [
  { title: 'Forward speed', secondaryTitle: 'Target speed', unit: 'm/s', fields: [['u_mps', 'Speed'], ['target_u_mps', 'Target']] },
  { title: 'Cross-track error', unit: 'm', fields: [['e_y_m', 'Cross-track']], bands: [{ from: -0.05, to: 0.05 }] },
  { title: 'Heading error', unit: 'rad', fields: [['e_psi_rad', 'Heading']] },
  { title: 'Steering', secondaryTitle: 'Steering command', unit: 'rad', fields: [['actual_steering_rad', 'Actual'], ['issued_command_steering_rad', 'Command']] },
  { title: 'Throttle', secondaryTitle: 'Throttle command', unit: 'ratio', fields: [['actual_published_command_throttle', 'Published'], ['issued_command_throttle', 'Command']] },
];
const gateBudget = [{ value: 22, label: '22 ms budget' }];
const solverTimeCharts = [
  { title: 'Solve and gate time', unit: 'ms', fields: [['node_solve_ms', 'Solve'], ['callback_to_gate_ms', 'Gate']], references: gateBudget },
  { title: 'SQP iterations', unit: 'iterations', fields: [['sqp_iterations_attempted', 'Attempted', 2], ['sqp_iterations_accepted', 'Accepted', 3]], mode: 'step' },
];
const clearanceChart = { title: 'Physical clearance', unit: 'mm', fields: [['physical_clearance_m', 'Clearance', 4]], factor: 1000 };

function plot({ title, unit, fields, bands, references, factor = 1, mode }, data, signal, startup = null) {
  const series = fields.flatMap(([key, name, color], index) => data.laps.map(({ lap, x, values, cycleTime }) => ({
    name, color: color ?? index, mode, group: lap ? `Lap ${lap}` : 'Outside laps', x, cycleTime,
    y: values[key].map((value) => Number.isFinite(value) ? factor * value : null),
  })));
  const ceiling = startupCeiling(series, startup);
  return { ...lineChart({
    title, unit, bands, references, signal, series, yCeiling: ceiling,
    xLabel: data.x_key === 't_s' ? 'Time (s)' : 'Progress (m)', xTime: data.x_key === 't_s',
  }), ceiling };
}

function overlayPlots(data, laps, signal, chartList) {
  const groups = [];
  for (let start = 0; start < laps.length; start += SERIES_LIMIT) {
    const group = laps.slice(start, start + SERIES_LIMIT);
    const byTime = data.x_key === 't_s';
    const suffix = laps.length > SERIES_LIMIT ? ` · Laps ${group[0].lap}–${group.at(-1).lap}` : '';
    for (const { title, secondaryTitle, unit, fields, bands } of drivingCharts) {
      const charts = fields.map(([field], index) => lineChart({
        title: (index === 0 ? title : secondaryTitle) + suffix, unit, bands, signal,
        xLabel: byTime ? 'Time from lap start (s)' : 'Distance from lap start (m)', xTime: byTime,
        series: group.map(({ values, ...lap }) => ({ ...lap, y: values[field] })),
      }));
      chartList.push(...charts);
      groups.push(charts.length > 1 ? h('div', { class: 'run-two' }, charts.map(({ el }) => el)) : charts[0].el);
    }
  }
  return groups;
}

function cols(specs) { return specs.flatMap(({ fields }) => fields.map(([key]) => key)); }
function series(run, fields, x, signal, max_points = 1500) {
  return api.get(runApi(run.id, '/series', { cols: fields.join(','), x, max_points }), { signal });
}

export function needsAnalysis(run, analyze) {
  return card({ body: unavailable('Analysis required', 'Generate the MPC report and cycle telemetry from the recorded bag.',
    run.source === 'trial' ? button({ label: 'Analyze this run', variant: 'primary', onclick: analyze }) : null) });
}

export function driving(run, signal, analyze) {
  if (!run.analysis.cycles) return needsAnalysis(run, analyze);
  const stack = h('div', { class: 'run-stack' });
  let active, lap = 'all', axis = 'progress_m', mode = 'overlay';
  const cache = new Map();
  function read(axis) {
    if (!cache.has(axis)) cache.set(axis, series(run, cols(drivingCharts), axis, signal).catch((error) => {
      cache.delete(axis);
      throw error;
    }));
    return cache.get(axis);
  }
  function load() {
    active?.abort();
    active = new AbortController();
    const scope = AbortSignal.any([signal, active.signal]);
    return loadInto(stack, read(axis), (data) => {
      const charts = [];
      const overlay = lap !== 'all' || mode === 'overlay' ? lapOverlay(data, run.laps, lap) : [];
      let panels;
      if (overlay.length) panels = overlayPlots(data, overlay, scope, charts);
      else {
        const displayed = lap === 'all' ? data : { ...data, laps: data.laps.filter((row) => row.lap === Number(lap)) };
        charts.push(...drivingCharts.map((spec) => plot(spec, displayed, scope)));
        panels = charts.map(({ el }) => el);
      }
      const remove = syncCursor(charts);
      scope.addEventListener('abort', remove, { once: true });
      return h('div', { class: 'run-stack' }, panels);
    }, scope, 'Driving data unavailable');
  }
  const modeSwitch = pills('Lap display', [['overlay', 'Lap overlay'], ['continuous', 'Continuous']], mode,
    (value) => { mode = value; load(); });
  const element = h('div', { class: 'run-stack' },
    h('div', { class: 'run-toolbar surface' },
      pills('Lap', lapChoices(run.laps), lap, (value) => { lap = value; modeSwitch.hidden = lap !== 'all'; load(); }),
      h('div', { class: 'run-actions' },
        pills('Horizontal axis', [['progress_m', 'Progress'], ['t_s', 'Time']], axis, (value) => { axis = value; load(); }),
        modeSwitch)),
    stack);
  element.ready = load();
  return element;
}

const heatMetrics = {
  gate_ms_p95: ['Gate p95', 'ms'],
  max_abs_cross_track_m: ['Max cross-track error', 'm'],
  speed_error_rmse_mps: ['Speed RMSE', 'm/s'],
};

function progressHeat(run, signal) {
  const panel = h('div', { class: 'run-two' });
  const circuitField = h('div');
  const bins = run.report?.per_progress_bin ?? [];
  if (!bins.length) return card({ body: unavailable('No progress bins', 'The report has no scored progress-bin measurements.') });
  let metric = 'gate_ms_p95', circuit = 0, assets, active;
  function refresh() {
    if (!assets) return;
    active?.abort();
    active = new AbortController();
    const scope = AbortSignal.any([signal, active.signal]);
    const [label, unit] = heatMetrics[metric];
    const { map, line } = assets;
    const length = line?.length_m;
    const start = Number.isFinite(length) ? circuit * length : -Infinity;
    const end = Number.isFinite(length) ? start + length : Infinity;
    const samples = bins.filter((bin) => bin.end_m > start && bin.start_m < end)
      .map((bin) => ({ start_m: Math.max(bin.start_m, start), end_m: Math.min(bin.end_m, end), value: bin[metric] }));
    const spread = extent(samples.map(({ value }) => value));
    const strip = heatStrip({ title: `${label} by progress`, unit, samples, signal: scope });
    const mapLayer = line && referenceLayer(line, line.s.map((s) =>
      samples.find((bin) => bin.start_m <= start + s && start + s < bin.end_m)?.value), unit, label);
    if (mapLayer) mapLayer.domain = spread;
    panel.replaceChildren(strip.el, line ? mapView({ map, signal: scope, title: 'Progress bins on reference',
      layers: [mapLayer] }).el : card({ body: unavailable('Reference unavailable', 'A raceline is required to locate the progress bins.') }));
  }
  const el = h('div', { class: 'run-stack' }, h('div', { class: 'run-toolbar surface' },
    selectField('Progress-bin metric', Object.entries(heatMetrics).map(([key, [label]]) => [key, label]),
      (value) => { metric = value; refresh(); }), circuitField), panel);
  el.ready = referenceData(run, signal).then((value) => {
    if (signal.aborted) return;
    assets = value;
    if (value.line?.length_m > 0) {
      const first = Math.max(0, Math.floor(Math.min(...bins.map((bin) => bin.start_m)) / value.line.length_m));
      const last = Math.min(first + 127, Math.ceil(Math.max(...bins.map((bin) => bin.end_m)) / value.line.length_m) - 1);
      const circuits = Array.from({ length: Math.max(1, last - first + 1) }, (_, index) => first + index);
      circuit = circuits[0];
      if (circuits.length > 1) circuitField.append(selectField('Circuit', circuits.map((i) => [String(i), `Circuit ${i + 1}`]),
        (value) => { circuit = Number(value); refresh(); }));
    }
    refresh();
  }).catch((error) => { if (!signal.aborted) panel.replaceChildren(unavailable('Progress map unavailable', error.message)); });
  return el;
}

export function solver(run, signal, analyze) {
  if (!run.analysis.cycles) return needsAnalysis(run, analyze);
  const plotsHost = h('div', { class: 'run-stack' });
  const heat = progressHeat(run, signal);
  const fields = [...cols(solverTimeCharts), ...cols([clearanceChart]), 'status', 'progress_m'];
  const ready = loadInto(plotsHost, series(run, fields, 't_s', signal, 4000), (timing) => {
    const startup = startupCycle(timing);
    const timeCharts = solverTimeCharts.map((spec) => plot(spec, timing, signal, startup));
    const clearance = { x_key: 'progress_m',
      laps: timing.laps.map((row) => ({ ...row, x: row.values.progress_m, cycleTime: row.x })) };
    const clearancePlot = plot(clearanceChart, clearance, signal, startup);
    const capped = [...timeCharts, clearancePlot].filter(({ ceiling }) => ceiling != null);
    const startupToggle = capped.length ? h('div', { class: 'run-toolbar surface' }, toggle({
      label: 'Show startup cycle', checked: false,
      onChange: (show) => capped.forEach((chart) => chart.setYCeiling(show ? undefined : chart.ceiling)),
    })) : null;
    const gateHistogram = histogram({ title: 'Gate time distribution', unit: 'ms', signal,
      binned: run.report?.gate_histogram, values: timing.laps.flatMap((lap) => lap.values.callback_to_gate_ms) });
    const strip = statusStrip({ samples: timing.laps.flatMap(({ x, values }) => x.map((time, i) =>
      ({ x: time, value: values.status[i] }))).sort((a, b) => a.x - b.x), signal });
    const remove = syncCursor(timeCharts);
    signal.addEventListener('abort', remove, { once: true });
    return h('div', { class: 'run-stack' }, startupToggle, h('div', { class: 'run-two' }, timeCharts[0].el, gateHistogram.el),
      timeCharts[1].el, strip.el, clearancePlot.el);
  }, signal, 'Solver data unavailable');
  const element = h('div', { class: 'run-stack' }, plotsHost, heat);
  element.ready = Promise.all([ready, heat.ready]);
  return element;
}
