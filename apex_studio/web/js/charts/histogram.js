import { markChart, valueDomain } from './marks.js';
import { extent, tickText } from './scale.js';

export function bins(values, count = 20) {
  const finite = values.filter(Number.isFinite);
  if (!finite.length) return [];
  const [lo, hi] = extent(finite);
  const step = (hi - lo) / count;
  const result = Array.from({ length: count }, (_, i) => ({ from: lo + i * step, to: lo + (i + 1) * step, count: 0 }));
  for (const value of finite) result[Math.min(count - 1, Math.floor((value - lo) / step))].count++;
  return result;
}

export function histogram({ title, unit, values, signal, binned }) {
  const marks = (binned ?? bins(values)).map(({ from, to, count }) => ({
    from, to, x: from, value: count, color: 0, label: `${tickText(from)}–${tickText(to)} ${unit}`,
    detail: `${count} cycles`,
  }));
  return markChart({ title, unit: 'cycles', xLabel: unit, marks, signal,
    xDomain: marks.length ? [marks[0].from, marks.at(-1).to] : [0, 1], yDomain: valueDomain(marks) });
}
