import { intervalTicks, markChart } from './marks.js';
import { extent, tickText } from './scale.js';

export function categories(values) {
  const labels = [...new Set(values.filter(Boolean))].sort();
  return labels.length <= 8 ? labels : [...labels.slice(0, 7), 'Other'];
}

export function statusStrip({ samples, signal }) {
  const statuses = categories(samples.map(({ value }) => value));
  const marks = [];
  for (const [i, sample] of samples.entries()) {
    if (!sample.value) continue;
    const from = sample.x, to = samples[i + 1]?.x ?? sample.x + 0.025;
    const group = statuses.includes(sample.value) ? sample.value : 'Other';
    const last = marks.at(-1);
    if (last?.group === group && last.to === from) last.to = to;
    else marks.push({ from, to, x: from, label: group, group, color: statuses.indexOf(group), shape: 'cell' });
  }
  for (const mark of marks) mark.detail = `${tickText(mark.from)}–${tickText(mark.to)} s`;
  const domain = extent(marks.flatMap(({ from, to }) => [from, to]));
  return markChart({ title: 'Controller status', xLabel: 'Time (s)', xDomain: domain, yDomain: [0, 1],
    marks, signal, strip: true, xTime: true, legend: statuses.map((name, color) => ({ name, color })),
    rows: marks, columns: [{ key: 'label', label: 'Status' }, { key: 'detail', label: 'Recorder interval' }],
  });
}

export function heatStrip({ title, unit, samples, signal }) {
  const [lo, hi] = extent(samples.map(({ value }) => value));
  const marks = samples.filter(({ value }) => Number.isFinite(value)).map(({ start_m: from, end_m: to, value }) => ({
    from, to, x: from, value, magnitude: (value - lo) / (hi - lo), shape: 'cell',
    label: `${tickText(from)}–${tickText(to)} m`,
  }));
  const domain = extent(marks.flatMap(({ from, to }) => [from, to]));
  return markChart({ title, unit, xLabel: 'Progress (m)', xDomain: domain, yDomain: [0, 1],
    xTicks: intervalTicks(domain, false), marks, signal, strip: true,
    legend: [{ name: tickText(lo), value: 0 }, { name: tickText(hi), value: 1 }],
  });
}
