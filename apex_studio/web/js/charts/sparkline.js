import { extent, linear } from './scale.js';

export function sparkline(values, label = 'Lap times') {
  const width = 72, height = 20;
  const make = (name) => document.createElementNS('http://www.w3.org/2000/svg', name);
  const svg = make('svg');
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.setAttribute('class', 'sparkline');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', label);
  const finite = values.filter(Number.isFinite);
  if (!finite.length) return svg;
  const y = linear(extent(finite), [height - 3, 3]);
  const x = linear([0, Math.max(1, finite.length - 1)], [3, width - 3]);
  const points = make(finite.length === 1 ? 'circle' : 'polyline');
  if (finite.length === 1) {
    points.setAttribute('cx', x(0)); points.setAttribute('cy', y(finite[0])); points.setAttribute('r', 3);
  } else points.setAttribute('points', finite.map((value, i) => `${x(i)},${y(value)}`).join(' '));
  svg.append(points);
  return svg;
}
