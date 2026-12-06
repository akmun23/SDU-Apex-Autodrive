export function decimate(x, y, toPixel, threshold = 4000) {
  if (x.length <= threshold) return x.map((_, i) => i);
  const out = [];
  let active, bucket, low, high;
  function flush() {
    if (!active) return;
    if (low === high) out.push(low);
    else out.push(Math.min(low, high), Math.max(low, high));
    active = false;
  }
  for (let i = 0; i < x.length; i++) {
    if (!Number.isFinite(x[i]) || !Number.isFinite(y[i])) {
      flush();
      if (!out.length || Number.isFinite(y[out.at(-1)])) out.push(i);
      continue;
    }
    const pixel = Math.floor(toPixel(x[i]));
    if (!active || pixel !== bucket) {
      flush();
      active = true;
      bucket = pixel;
      low = high = i;
    }
    if (y[i] < y[low]) low = i;
    if (y[i] > y[high]) high = i;
  }
  flush();
  if (out[0] !== 0) out.unshift(0);
  if (out.at(-1) !== x.length - 1) out.push(x.length - 1);
  return out;
}

export function nearestIndex(values, target) {
  let index = -1, distance = Infinity;
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) continue;
    const candidate = Math.abs(values[i] - target);
    if (candidate < distance) {
      index = i;
      distance = candidate;
    }
  }
  return index;
}
