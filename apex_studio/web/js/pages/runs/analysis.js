import { api } from '../../core/api.js';
import { h } from '../../core/dom.js';
import { lapLabel } from '../../core/format.js';
import { progressBars } from '../../charts/bars.js';
import { lineChart } from '../../charts/chart.js';
import { SERIES_LIMIT } from '../../charts/colors.js';
import { histogram } from '../../charts/histogram.js';
import { finiteRange } from '../../charts/scale.js';
import { statusStrip } from '../../charts/strip.js';
import { syncCursor } from '../../charts/sync.js';
import { mapView } from '../../map/mapview.js';
import { button, card } from '../../ui/primitives.js';
import { switch as toggle } from '../../ui/form.js';
import { lapChoices, loadInto, pills, referenceData, referenceLayer, runApi, selectField, unavailable } from './common.js';
import { lapDisplay, startupCeiling, startupCycle } from './series.js';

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

const scaleReadings = (values, factor) => factor === 1 ? values
  : values.map((value) => Number.isFinite(value) ? factor * value : null);

function plot({ title, unit, fields, bands, references, factor = 1, mode }, data, signal, startup) {
  const series = fields.flatMap(([key, name, color], index) => data.laps.map(({ lap, x, values, cycleTime }) => ({
    name, color: color ?? index, mode, group: lapLabel(lap, data.warmup_lap), x, cycleTime,
    y: scaleReadings(values[key], factor),
  })));
  return linePlot({
    title, unit, bands, references, signal, series,
    xLabel: data.x_key === 't_s' ? 'Time (s)' : 'Progress (m)', xTime: data.x_key === 't_s',
  }, startup);
}

function linePlot(options, startup) {
  const ceiling = startupCeiling(options.series, startup);
  return { ...lineChart({ ...options, yCeiling: ceiling }), ceiling };
}

function overlayPlots(data, laps, specs, signal, chartList, startup) {
  const groups = [];
  for (let start = 0; start < laps.length; start += SERIES_LIMIT) {
    const group = laps.slice(start, start + SERIES_LIMIT);
    const byTime = data.x_key === 't_s';
    const suffix = laps.length > SERIES_LIMIT ? ` · Laps ${group[0].lap}–${group.at(-1).lap}` : '';
    for (const { title, secondaryTitle, unit, fields, bands, references, factor = 1 } of specs) {
      const charts = fields.map(([field], index) => linePlot({
        title: (index === 0 ? title : secondaryTitle) + suffix, unit, bands, references, signal,
        xLabel: byTime ? 'Time from lap start (s)' : 'Distance from lap start (m)', xTime: byTime,
        series: group.map(({ values, ...lap }) => ({ ...lap, y: scaleReadings(values[field], factor) })),
      }, startup));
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
  let active, lap = 'all', axis = 'progress_m';
  const display = lapDisplay(load);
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
      const overlay = display.overlays(data, run.laps, lap);
      let panels;
      if (overlay.length) panels = overlayPlots(data, overlay, drivingCharts, scope, charts);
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
  const element = h('div', { class: 'run-stack' },
    h('div', { class: 'run-toolbar surface' },
      pills('Lap', lapChoices(run.laps), lap, (value) => { lap = value; display.el.hidden = lap !== 'all'; load(); }),
      h('div', { class: 'run-actions' },
        pills('Horizontal axis', [['progress_m', 'Progress'], ['t_s', 'Time']], axis, (value) => { axis = value; load(); }),
        display.el)),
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
  const bins = run.report?.per_progress_bin ?? [];
  if (!bins.length) return card({ body: unavailable('No progress bins', 'Progress bins require a reference length and scored cycle telemetry.') });
  let metric = 'gate_ms_p95', assets, active;
  function refresh() {
    if (!assets) return;
    active?.abort();
    active = new AbortController();
    const scope = AbortSignal.any([signal, active.signal]);
    const [label, unit] = heatMetrics[metric];
    const { map, line } = assets;
    const samples = bins.map((bin) => ({ start_m: bin.start_m, end_m: bin.end_m, value: bin[metric] }));
    const domain = finiteRange(samples.map(({ value }) => value));
    const bars = progressBars({ title: `${label} by progress`, unit, samples, domain, signal: scope });
    const mapLayer = line && referenceLayer(line, line.s.map((s) =>
      samples.find((bin) => bin.start_m <= s && s < bin.end_m)?.value), unit, label);
    if (mapLayer) {
      mapLayer.domain = domain;
      mapLayer.breakAt = mapLayer.values.map((value) => !Number.isFinite(value));
    }
    panel.replaceChildren(bars.el, line ? mapView({ map, signal: scope, title: 'Progress bins on reference',
      cropToTrack: true, layers: [mapLayer] }).el : card({ body: unavailable('Reference unavailable', 'The raceline used in this run is required to locate the progress bins.') }));
  }
  const el = h('div', { class: 'run-stack' }, h('div', { class: 'run-toolbar surface' },
    selectField('Progress-bin metric', Object.entries(heatMetrics).map(([key, [label]]) => [key, label]),
      (value) => { metric = value; refresh(); })), panel);
  el.ready = referenceData(run, signal).catch(() => ({})).then((value) => {
    if (signal.aborted) return;
    assets = value;
    refresh();
  });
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
    const clearance = { x_key: 'progress_m', warmup_lap: timing.warmup_lap,
      laps: timing.laps.map((row) => ({ ...row, x: row.values.progress_m, cycleTime: row.x })) };
    const clearanceHost = h('div', { class: 'run-stack' });
    let active, clearanceCharts = [], showStartup = false;
    const display = lapDisplay(drawClearance);
    const startupToggle = h('div', { class: 'run-toolbar surface' }, toggle({
      label: 'Show startup cycle', checked: false,
      onChange: (show) => { showStartup = show; updateCeilings(); },
    }));
    function updateCeilings() {
      const capped = [...timeCharts, ...clearanceCharts].filter(({ ceiling }) => ceiling != null);
      startupToggle.hidden = !capped.length;
      capped.forEach((chart) => chart.setYCeiling(showStartup ? undefined : chart.ceiling));
    }
    function drawClearance() {
      active?.abort();
      active = new AbortController();
      const scope = AbortSignal.any([signal, active.signal]);
      const overlay = display.overlays(clearance, run.laps);
      clearanceCharts = [];
      if (overlay.length) {
        clearanceHost.replaceChildren(...overlayPlots(clearance, overlay, [clearanceChart], scope, clearanceCharts, startup));
      } else {
        const chart = plot(clearanceChart, clearance, scope, startup);
        clearanceCharts.push(chart);
        clearanceHost.replaceChildren(chart.el);
      }
      updateCeilings();
    }
    drawClearance();
    const gateHistogram = histogram({ title: 'Gate time distribution', unit: 'ms', signal,
      binned: run.report?.gate_histogram, values: timing.laps.flatMap((lap) => lap.values.callback_to_gate_ms) });
    const strip = statusStrip({ samples: timing.laps.flatMap(({ x, values }) => x.map((time, i) =>
      ({ x: time, value: values.status[i] }))).sort((a, b) => a.x - b.x), signal });
    const remove = syncCursor(timeCharts);
    signal.addEventListener('abort', remove, { once: true });
    return h('div', { class: 'run-stack' }, startupToggle, h('div', { class: 'run-two' }, timeCharts[0].el, gateHistogram.el),
      timeCharts[1].el, strip.el, h('div', { class: 'run-toolbar surface' }, display.el), clearanceHost);
  }, signal, 'Solver data unavailable');
  const element = h('div', { class: 'run-stack' }, plotsHost, heat);
  element.ready = Promise.all([ready, heat.ready]);
  return element;
}
