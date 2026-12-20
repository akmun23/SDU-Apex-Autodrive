import { h } from '../../core/dom.js';
import { lineChart } from '../../charts/chart.js';
import { mapView } from '../../map/mapview.js';
import { card } from '../../ui/primitives.js';
import { facts, withUnit } from './common.js';

const labels = {
  ground_truth: 'Actual path · Unity ground truth',
  estimate: 'Estimated path · localization',
};

const pathLayer = (path, name, color, options = {}) => ({
  x: path.x, y: path.y, breakAt: path.break_at, isolatedDots: Boolean(path.t_s), name, color, ...options,
  readout: (i) => [
    path.t_s ? `Recording time: ${withUnit(path.t_s[i], 's', 2)}` : 'Planned path, not a sensor measurement',
    `x ${withUnit(path.x[i], 'm', 2)} · y ${withUnit(path.y[i], 'm', 2)}`,
  ],
});
function routeMap(layers, signal, title, note, map, peaks = []) {
  const markers = peaks.map(({ x, y, label }) => ({ x, y, label, kind: 'corner' }));
  const view = mapView({ layers, map, signal, title, markers });
  return h('div', { class: 'bag-route run-stack' }, view.el, h('p', { class: 'secondary bag-caption' }, note),
    peaks.length ? h('ul', { class: 'bag-peaks' }, peaks.map(({ label, text, t_s }) => h('li', null,
      h('strong', null, `${label}. `), text, Number.isFinite(t_s) ? ` · ${withUnit(t_s, 's', 2)} into the recording` : null))) : null);
}

const mm = (value) => withUnit(Number.isFinite(value) ? value * 1000 : null, 'mm', 1);

function directionalError(value, signal) {
  const split = value.directional;
  if (!split) return h('p', { class: 'secondary bag-caption' },
    'Side and forward errors are unavailable without a usable ground-truth heading.');
  const direction = (n, positive, negative) => Math.abs(n) < 0.00005
    ? '0 mm' : `${mm(Math.abs(n))} ${n > 0 ? positive : negative}`;
  const axes = [
    ['Sideways', split.left, 'left', 'right', 1],
    ['Forward / back', split.forward, 'ahead', 'behind', 2],
  ];
  return h('details', { class: 'bag-details surface', open: true },
    h('summary', null, 'Sideways and forward / back error'),
    h('p', { class: 'secondary bag-caption' },
      `Measured relative to the car’s true heading, not the raceline. Positive means left or ahead. ${split.samples} of ${value.matched_estimates} matched poses had a usable heading.`),
    h('div', { class: 'bag-measures' }, facts(axes.flatMap(([label, axis, positive, negative]) => [
      [`${label} · median bias`, direction(axis.signed_median_m, positive, negative)],
      [`${label} · P95 absolute error`, mm(axis.p95_abs_m)],
    ]))),
    split.t_s.length > 1 ? lineChart({
      title: 'Signed localization error over time', unit: 'mm', signal, xTime: true,
      xLabel: 'Recording time (s)',
      series: axes.map(([name, axis, , , color]) => ({
        name, x: split.t_s, y: axis.signed_m.map((v) => v * 1000), color, mode: 'points',
      })),
    }).el : null);
}

function comparison({ title, description, name, color, value, signal, localization = false }) {
  const children = [h('p', { class: 'secondary' }, description)];
  if (Number.isInteger(value?.eligible_estimates) && Number.isInteger(value?.matched_estimates)) {
    const matched = value.matched_estimates, eligible = value.eligible_estimates;
    children.push(h('p', { class: matched < eligible ? 'bag-unavailable' : 'secondary bag-caption' },
      `Matched ${matched} of ${eligible} eligible estimates to Unity ground truth.${matched < eligible
        ? ' Unmatched estimates are not included in the error statistics.' : ''}`));
  }
  if (value?.status !== 'ready') {
    children.push(h('p', { class: 'bag-unavailable' }, value?.reason || 'Not enough recorded data for this comparison.'));
    return card({ title, body: h('div', { class: 'bag-comparison' }, children) });
  }

  children.push(h('div', { class: 'bag-measures' }, facts([
    ['Typical · median', mm(value.median_m)], ['95th percentile', mm(value.p95_m)],
    ['Largest observed', mm(value.max_m)], ['Compared samples', value.samples],
  ])));
  if (localization) children.push(directionalError(value, signal));
  children.push(h('p', { class: 'secondary bag-caption' }, value.method));
  const series = value.t_s && value.error_m ? [{
    name, x: value.t_s, y: value.error_m.map((v) => Number.isFinite(v) ? v * 1000 : null), color, mode: 'points',
  }] : [];
  if (series[0]?.x.length > 1) children.push(lineChart({
    title: `${name} over time`, unit: 'mm', series, signal, xTime: true,
    xLabel: 'Recording time (s)',
  }).el);
  return card({ title, body: h('div', { class: 'bag-comparison' }, children) });
}

export function bagAnalysis(data, signal) {
  const { reference, estimate, ground_truth: truth, tracking, localization, map } = data;
  // Only draw layers together when the API puts them in the same frame.
  const groups = new Map();
  const add = (frame, layer) => {
    if (!layer.x?.length) return;
    if (!groups.has(frame)) groups.set(frame, []);
    groups.get(frame).push(layer);
  };
  if (reference) add(reference.frame ?? 'map', pathLayer(reference, `Planned raceline · ${reference.name}`, 0,
    { dash: [6, 5], width: 3, closed: true }));
  if (truth) add(truth.frame, pathLayer(truth, labels.ground_truth, 2, { width: 3 }));
  if (estimate) add(estimate.frame, pathLayer(estimate, labels.estimate, 1, { dash: [3, 5], width: 2 }));
  const peaks = [
    { ...tracking?.peak_point, label: '1', text: tracking?.source === 'estimate'
      ? 'Largest sampled distance to the raceline (estimated path only)' : 'Largest sampled distance to the raceline' },
    { ...localization?.peak_point, label: '2', text: 'Largest matched localization error (at the ground-truth position)' },
  ].filter(({ x, y }) => Number.isFinite(x) && Number.isFinite(y));
  const notes = [
    !reference && data.reference_reason,
    truth?.transform_source && `World-to-map alignment: ${truth.transform_source}`,
    (estimate?.limited || truth?.limited)
      && 'Some pose samples could not be used. Paths and metrics cover the subset read.',
    estimate && truth && estimate.frame !== truth.frame
      && `Localization uses the “${estimate.frame}” frame, but Unity truth is in “${truth.frame}”. They are shown separately so the plot does not imply a verified alignment.`,
  ].filter(Boolean);
  return h('div', { class: 'run-stack bag-analysis' },
    card({ title: 'Driving & localization', body: h('div', { class: 'bag-comparison' },
      h('p', { class: 'secondary' }, 'Tracking compares the driven path with the plan. The recorded map pose shows where the car’s localization thought it was; Unity ground truth shows where it actually was. The two positions are only compared when they share the same frame and a usable timestamp.'),
      !groups.size ? h('p', { class: 'bag-unavailable' }, 'No usable path was recorded.') : null,
      notes.map((note) => h('p', { class: 'bag-unavailable' }, note))) }),
    [...groups].map(([frame, layers]) => routeMap(layers, signal,
      frame === 'map' ? 'Paths on the track' : `Path in “${frame || 'unknown'}” coordinates`,
      frame === 'map' ? (map ? 'Walls are from the exact map identified in the run manifest. '
        : 'No verified map background is available. ') + 'The paths share the track coordinate frame.'
        : 'Recorded pose frame. Positions from different frames cannot be compared directly.',
      frame === 'map' ? map : null, frame === 'map' ? peaks : [])),
    h('div', { class: 'run-two' },
      comparison({ title: 'Tracking · path vs raceline', description: tracking?.source === 'estimate'
        ? 'Estimated path only: useful for inspecting what the car believed, not how far it actually strayed.'
        : 'Distance from the driven position to the closest point on the planned raceline. Smaller means closer to the plan.',
      name: 'Distance to the raceline', color: tracking?.source === 'estimate' ? 1 : 2, value: tracking, signal }),
      comparison({ title: 'Localization · estimate vs true position',
        description: 'Distance between estimated and true positions at matching times. Smaller means more accurate localization.',
        name: 'Position error', color: 1, value: localization, signal, localization: true })),
    data.notes?.map((note) => h('p', { class: 'secondary bag-caption' }, note)));
}
