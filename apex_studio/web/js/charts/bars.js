import { h } from '../core/dom.js';
import { formatNumber, lapLabel } from '../core/format.js';
import { markChart, valueDomain } from './marks.js';
import { extent, finiteRange, tickText } from './scale.js';

export function lapBarData(laps, reference, best) {
  const visible = laps.filter(({ time_s }) => Number.isFinite(time_s));
  const state = ({ lap, warmup }) => !warmup && lap === best ? 'Best' : '';
  const marks = visible.map((row) => {
    const { lap, time_s: value, warmup } = row;
    return { from: lap - 0.5, to: lap + 0.5, x: lap, value, color: warmup ? null : lap === best ? 1 : 0,
      label: [lapLabel(lap), state(row)].filter(Boolean).join(' · '), valueLabel: value.toFixed(3) };
  });
  if (!marks.length) return { marks, domain: [0, 1], caption: '' };
  const scored = visible.filter(({ warmup }) => !warmup);
  const [low, high] = finiteRange(scored.map(({ time_s }) => time_s), [reference])
    ?? finiteRange(visible.map(({ time_s }) => time_s));
  const pad = Math.max(0.02, (high - low) * 0.12);
  const bottom = Math.max(0, Math.floor((low - pad) * 1000) / 1000);
  const caption = [`Axis starts at ${bottom.toFixed(3)} s`, ...visible.filter((row) => row.warmup || state(row)).map((row) => [lapLabel(row.lap), state(row)].filter(Boolean).join(' · '))].join('  ·  ');
  return { marks, domain: [bottom, high + pad * 1.5], caption };
}

export function lapBars({ laps, reference, best, signal }) {
  const { marks, domain, caption } = lapBarData(laps, reference, best);
  const references = Number.isFinite(reference) ? [{ value: reference, label: `Reference ${reference.toFixed(3)} s` }] : [];
  return markChart({ title: 'Lap times', unit: 's', xLabel: 'Lap', marks, references, signal,
    xDomain: [0.5, Math.max(1, ...marks.map(({ x }) => x)) + 0.5], yDomain: domain, barBaseline: domain[0],
    note: caption ? h('p', { class: 'chart-note secondary' }, caption) : null,
    xTicks: marks.filter((_, i) => i % Math.max(1, Math.ceil(marks.length / 14)) === 0).map(({ x }) => [x, x === 1 ? 'Warm-up' : x - 1]),
    columns: [{ key: 'label', label: 'Lap' }, { key: 'value', label: 'Lap time (s)', numeric: true, render: (time) => time.toFixed(3) }],
  });
}

export function lapDots(runs, signal) {
  const marks = runs.flatMap((run, color) => run.laps.map(({ lap, time_s: time }) => ({
    x: time, value: color + 1, color, shape: 'dot', group: run.id, label: `${run.id} · ${lapLabel(lap)}`,
    detail: `${time.toFixed(3)} s`,
  })));
  return markChart({ title: 'Lap-time distribution', xLabel: 'Lap time (s)', marks, signal,
    xDomain: extent(marks.map(({ x }) => x)), yDomain: [0, runs.length + 1],
    rows: marks, columns: [{ key: 'label', label: 'Lap' }, { key: 'detail', label: 'Time' }],
    legend: runs.map((run, color) => ({ name: run.id, color })),
  });
}

export function progressBars({ title, unit, samples, domain, signal }) {
  const [lo, hi] = domain ?? [0, 0];
  const rows = samples.map(({ start_m: from, end_m: to, value }) => ({
    from, to, value, magnitude: lo === hi ? 0.5 : (value - lo) / (hi - lo),
    label: `${formatNumber(from, 2)}–${formatNumber(to, 2)}\u2009m`,
  }));
  const marks = rows.filter(({ value }) => Number.isFinite(value));
  return markChart({ title, unit, xLabel: 'Distance along reference (m)', marks, rows, signal,
    xDomain: [samples[0].start_m, samples.at(-1).end_m], yDomain: valueDomain(marks),
    columns: [{ key: 'label', label: 'Distance range' }, { key: 'value', label: unit, numeric: true, render: tickText }],
  });
}
