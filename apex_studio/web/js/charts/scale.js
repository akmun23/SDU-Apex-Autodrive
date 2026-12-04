export function linear([lo, hi], [first, last]) {
  const slope = (last - first) / (hi - lo || 1);
  const scale = (value) => first + (value - lo) * slope;
  scale.invert = (pixel) => lo + (pixel - first) / (slope || 1);
  return scale;
}

export function finiteRange(...series) {
  let lo = Infinity, hi = -Infinity;
  for (const values of series) {
    for (const value of values) {
      if (!Number.isFinite(value)) continue;
      lo = Math.min(lo, value);
      hi = Math.max(hi, value);
    }
  }
  return lo === Infinity ? null : [lo, hi];
}

export function extent(...series) {
  const [lo, hi] = finiteRange(...series) ?? [0, 1];
  if (lo === hi) {
    const padding = Math.abs(lo) * 0.1 || 1;
    return [lo - padding, hi + padding];
  }
  return [lo, hi];
}

export function niceTicks([lo, hi], count = 5, intervals = [1, 2, 2.5, 5, 10]) {
  const ideal = (hi - lo) / Math.max(1, count);
  if (!(ideal > 0) || !Number.isFinite(ideal)) return [lo];
  const base = 10 ** Math.floor(Math.log10(ideal));
  const step = intervals.find((candidate) => candidate * base >= ideal) * base;
  const first = Math.ceil(lo / step - 1e-10);
  const last = Math.floor(hi / step + 1e-10);
  return Array.from({ length: Math.max(0, last - first + 1) }, (_, index) =>
    Number(((first + index) * step).toPrecision(12)));
}

export function durationTicks(domain, count = 5) {
  const span = (domain[1] - domain[0]) / count;
  if (span < 5) return niceTicks(domain, count);
  const step = [5, 10, 15, 20, 30, 60, 120, 180, 300, 600, 900, 1800, 3600]
    .find((interval) => interval >= span);
  if (!step) return niceTicks(domain, count);
  return Array.from({ length: Math.max(0, Math.floor(domain[1] / step) - Math.ceil(domain[0] / step) + 1) },
    (_, index) => (Math.ceil(domain[0] / step) + index) * step);
}

export function tickText(value) {
  return Number.isFinite(value) ? String(Number(value.toPrecision(5))) : '—';
}

export function durationText(seconds) {
  if (seconds < 60) return tickText(seconds);
  return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
}
