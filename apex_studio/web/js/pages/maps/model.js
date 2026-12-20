import { diverging } from '../../charts/colors.js';
import { finiteRange } from '../../charts/scale.js';

export const LINE_LIMIT = 4;
export const METRICS = {
  speed: { label: 'Speed', unit: 'm/s', values: (line) => line.v },
  curvature: { label: '|Curvature|', unit: 'rad/m', values: (line) => line.kappa.map((value) =>
    Number.isFinite(value) ? Math.abs(value) : null) },
  accel: { label: 'Longitudinal acceleration', unit: 'm/s²', values: (line) => line.long },
};

export const UPLOAD_LIMIT = 4 << 20;

/** A catalog name the server accepts, taken from an uploaded file's name. */
export function importName(filename) {
  const stem = filename.replace(/\.[^.]*$/, '').replace(/[^A-Za-z0-9_-]+/g, '-');
  return stem.replace(/^[-_]+/, '').slice(0, 48).replace(/[-_]+$/, '');
}

export function toBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  let binary = '';
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(binary);
}

export function mapForLine(line, maps) {
  return maps.find(({ id }) => id === line.map_id) ?? maps[0];
}

export function detailHref(mapId, ids, metric = 'speed', compare = false) {
  const query = new URLSearchParams();
  if (ids) query.set('lines', ids.join(','));
  if (metric !== 'speed') query.set('color', metric);
  if (compare) query.set('compare', '1');
  return `#/maps/${encodeURIComponent(mapId)}${query.size ? '?' + query : ''}`.replaceAll('%2C', ',');
}

export function selectedIds(lines, value, mapId) {
  if (value === '') return [];
  const allowed = new Set(lines.map(({ id }) => id));
  const distinct = new Set(value?.split(',').filter((id) => allowed.has(id)));
  if (distinct.size) return [...distinct].slice(0, LINE_LIMIT);
  return lines.length ? [allowed.has(mapId) ? mapId : lines[0].id] : [];
}

export function selectLine(ids, id, checked) {
  if (!checked) return ids.filter((item) => item !== id);
  return ids.length < LINE_LIMIT && !ids.includes(id) ? [...ids, id] : ids;
}

export function lineColors(ids, current) {
  const colors = new Map(ids.filter((id) => current.has(id)).map((id) => [id, current.get(id)]));
  const used = new Set(colors.values());
  for (const [index, id] of ids.entries()) {
    if (colors.has(id)) continue;
    const pool = index === 0 ? [0, 1, 2, 3, 4] : [1, 2, 3, 4];
    const color = pool.find((entry) => !used.has(entry));
    colors.set(id, color);
    used.add(color);
  }
  return colors;
}

export function prepareLine(line, analysis) {
  const { lat_acc, long_acc, brake } = analysis?.profile ?? {};
  const kappa = lat_acc && line.kappa.some((value) => !Number.isFinite(value))
    ? lat_acc.map((value, i) => Number.isFinite(value) && line.v[i] > 0 ? value / line.v[i] ** 2 : null)
    : line.kappa;
  const lat = lat_acc ?? kappa.map((value, i) =>
    Number.isFinite(value) && Number.isFinite(line.v[i]) ? value * line.v[i] ** 2 : null);
  const corners = (analysis?.corners ?? []).map((corner) => ({
    ...corner, s_m: corner.s_m - line.s[0], start_s_m: corner.start_s_m - line.s[0],
  }));
  return {
    ...line, s: line.s.map((s) => s - line.s[0]), kappa, lat,
    long: long_acc ?? line.ax ?? line.s.map(() => null), brake: brake ?? [], corners,
  };
}

export function mapMetric(line, metric) {
  const { label, unit, values: read } = METRICS[metric];
  const values = read(line);
  const domain = finiteRange(values);
  const ramp = metric === 'accel' && domain ? (fraction, theme) => {
    const [lo, hi] = domain;
    const value = lo + (hi - lo) * fraction;
    const scale = value < 0 ? -lo : hi;
    return diverging(scale > 0 ? (1 + value / scale) / 2 : 0.5, theme);
  } : undefined;
  return { label, unit, values, domain, ramp };
}

export function cornerHighlight(line, corner) {
  const from = Math.max(0, corner.start_s_m);
  const end = from + corner.length_m;
  const regions = end > line.length_m
    ? [[from, line.length_m], [0, end - line.length_m]]
    : [[from, end]];
  return { x: corner.s_m, regions };
}

export function cornerBox(line, corner) {
  let minX = corner.x, maxX = corner.x, minY = corner.y, maxY = corner.y;
  const { regions } = cornerHighlight(line, corner);
  line.s.forEach((s, i) => {
    if (!regions.some(([from, to]) => s >= from && s <= to)) return;
    minX = Math.min(minX, line.x[i]); maxX = Math.max(maxX, line.x[i]);
    minY = Math.min(minY, line.y[i]); maxY = Math.max(maxY, line.y[i]);
  });
  const padding = Math.max(2, 0.2 * Math.max(maxX - minX, maxY - minY));
  return [minX - padding, minY - padding, maxX + padding, maxY + padding];
}

export function brakeRegions({ s, brake, length_m: length }) {
  const regions = [];
  let start;
  for (let i = 0; i <= brake.length; i++) {
    if (brake[i] && start == null) start = s[i];
    if (!brake[i] && start != null) {
      regions.push([start, s[i] ?? length]);
      start = undefined;
    }
  }
  return regions;
}

export function profileSeries(lines, colors) {
  return [
    { title: 'Speed', unit: 'm/s', key: 'v' },
    { title: 'Curvature', unit: 'rad/m', key: 'kappa' },
    { title: 'Longitudinal acceleration', unit: 'm/s²', key: 'long', regions: lines[0] ? brakeRegions(lines[0]) : [] },
    { title: 'Estimated path-normal acceleration', unit: 'm/s²', key: 'lat' },
  ].map(({ key, ...plot }) => ({
    ...plot, series: lines.map((line) => ({
      name: line.label, x: line.s, y: line[key], color: colors.get(line.id),
    })),
  }));
}

export function comparisonSeries(data) {
  return [
    ['Speed delta', 'm/s', 'dv'],
    ['Lateral offset', 'm', 'lateral_offset_m'],
    ['Cumulative time delta', 's', 'time_delta_s'],
  ].map(([title, unit, key]) => ({
    title, unit, series: [{ name: 'B relative to A', x: data.s, y: data[key] }],
    references: [{ value: 0 }],
  }));
}
