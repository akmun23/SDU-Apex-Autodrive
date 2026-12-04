import { h } from '../core/dom.js';
import { markChart } from './marks.js';
import { extent, finiteRange } from './scale.js';

export function lapBarData(laps, reference, best) {
  const visible = laps.filter(({ time_s }) => Number.isFinite(time_s));
  const state = ({ lap, warmup }) => warmup ? 'Warm-up' : lap === best ? 'Best' : '';
  const marks = visible.map((row) => {
    const { lap, time_s: value, warmup } = row;
    return { from: lap - 0.5, to: lap + 0.5, x: lap, value, color: warmup ? null : lap === best ? 1 : 0,
      label: [`Lap ${lap}`, state(row)].filter(Boolean).join(' · '), valueLabel: value.toFixed(3) };
  });
  if (!marks.length) return { marks, domain: [0, 1], caption: '' };
  const [low, high] = finiteRange(marks.map(({ value }) => value), [reference]);
  const pad = Math.max(0.02, (high - low) * 0.12);
  const bottom = Math.max(0, Math.floor((low - pad) * 1000) / 1000);
  const caption = [`Axis starts at ${bottom.toFixed(3)} s`, ...visible.filter(state).map((row) => `Lap ${row.lap} · ${state(row)}`)].join('  ·  ');
  return { marks, domain: [bottom, high + pad * 1.5], caption };
}

export function lapBars({ laps, reference, best, signal }) {
  const { marks, domain, caption } = lapBarData(laps, reference, best);
  const references = Number.isFinite(reference) ? [{ value: reference, label: `Reference ${reference.toFixed(3)} s` }] : [];
  return markChart({ title: 'Lap times', unit: 's', xLabel: 'Lap', marks, references, signal,
    xDomain: [0.5, Math.max(1, ...marks.map(({ x }) => x)) + 0.5], yDomain: domain, barBaseline: domain[0],
    note: caption ? h('p', { class: 'chart-note secondary' }, caption) : null,
    xTicks: marks.filter((_, i) => i % Math.max(1, Math.ceil(marks.length / 14)) === 0).map(({ x }) => [x, x]),
    columns: [{ key: 'label', label: 'Lap' }, { key: 'value', label: 'Lap time (s)', numeric: true, render: (time) => time.toFixed(3) }],
  });
}

export function lapDots(runs, signal) {
  const marks = runs.flatMap((run, color) => run.laps.map(({ lap, time_s: time, warmup }) => ({
    x: time, value: color + 1, color, shape: 'dot', group: run.id, label: `${run.id} · Lap ${lap}`,
    detail: `${time.toFixed(3)} s${warmup ? ' · Warm-up' : ''}`,
  })));
  return markChart({ title: 'Lap-time distribution', xLabel: 'Lap time (s)', marks, signal,
    xDomain: extent(marks.map(({ x }) => x)), yDomain: [0, runs.length + 1],
    rows: marks, columns: [{ key: 'label', label: 'Lap' }, { key: 'detail', label: 'Time' }],
    legend: runs.map((run, color) => ({ name: run.id, color })),
  });
}
