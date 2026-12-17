import { api } from '../../core/api.js';
import { h } from '../../core/dom.js';
import { badge } from '../../ui/badge.js';
import { empty } from '../../ui/empty.js';
import { skeleton } from '../../ui/skeleton.js';

export const outcomes = {
  complete: ['Complete', 'ok'], abort: ['Aborted', 'warn'], collision: ['Collision', 'bad'],
  fault: ['Fault', 'bad'], incomplete: ['Incomplete', 'neutral'], running: ['Running', 'info'],
};
export const runHref = (id, tab) => `#/runs/${encodeURIComponent(id)}${tab ? '/' + tab : id === 'compare' ? '/overview' : ''}`;
export const runApi = (id, endpoint = '', query = {}) =>
  `/api/runs/${encodeURIComponent(id)}${endpoint}${Object.keys(query).length ? '?' + new URLSearchParams(query) : ''}`;
export const fixed = (value, digits = 3) => Number.isFinite(value) ? value.toFixed(digits) : '—';
export const withUnit = (value, unit, digits = 3) => Number.isFinite(value) ? `${fixed(value, digits)} ${unit}` : '—';
export const delta = (value, digits = 3) => Number.isFinite(value) ? `${value > 0 ? '+' : ''}${fixed(value, digits)}` : '—';
export const referenceDelta = (run) => Number.isFinite(run.best_lap_s) && Number.isFinite(run.reference.lap_time_s)
  ? run.best_lap_s - run.reference.lap_time_s : null;
export const deltaTone = (value) => value > 0 ? 'warn' : value < 0 ? 'ok' : 'neutral';
export const short = (sha) => sha ? sha.replace(/^sha256:/, '').slice(0, 8) : '—';
const TRACK_NAMES = { icra: 'ICRA 2026' };
export const trackName = (name) => name ? TRACK_NAMES[name] ?? name[0].toUpperCase() + name.slice(1) : '—';

export function byteSize(bytes) {
  if (!Number.isFinite(bytes)) return '—';
  if (bytes < 1024) return `${bytes} B`;
  const exponent = Math.min(3, Math.floor(Math.log(bytes) / Math.log(1024)));
  return `${fixed(bytes / 1024 ** exponent, 1)} ${['B', 'KiB', 'MiB', 'GiB'][exponent]}`;
}

export function outcomeBadge(kind) {
  return badge(...(outcomes[kind] ?? outcomes.incomplete));
}

export function link(text, href, variant = 'secondary') {
  return h('a', { class: `button button-${variant} button-small`, href }, text);
}

export function unavailable(title, text, action) {
  return empty({ icon: 'activity', title, text, action });
}

export function loadInto(host, promise, render, signal, title = 'Data unavailable') {
  host.replaceChildren(skeleton({ label: 'Loading telemetry' }));
  return promise.then((data) => {
    if (signal.aborted) return;
    const element = render(data);
    host.replaceChildren(element);
    return element.ready;
  }).catch((error) => {
    if (!signal.aborted) host.replaceChildren(unavailable(title, error.message));
  });
}

export function pills(label, options, value, change) {
  const elements = options.map(([key, name]) => h('button', { type: 'button', class: 'filter-pill',
    'aria-pressed': key === value, onclick: () => {
      elements.forEach((element, index) => element.setAttribute('aria-pressed', String(options[index][0] === key)));
      change(key);
    },
  }, name));
  return h('div', { class: 'filter-pills', role: 'group', 'aria-label': label }, elements);
}

export function selectField(label, options, change, value) {
  return h('label', { class: 'run-select' }, h('span', null, label), h('select', {
    onchange: (event) => change(event.target.value),
  }, options.map(([key, text]) => h('option', { value: key, selected: key === value }, text))));
}

export function facts(rows) {
  return h('dl', { class: 'run-facts' }, rows.map(([label, value]) => h('div', null,
    h('dt', null, label), h('dd', null, value ?? '—'))));
}

export async function referenceData(run, signal) {
  const id = run.reference.id, mapId = run.reference.map_id ?? run.track;
  const [maps, line] = await Promise.all([
    mapId ? api.get('/api/maps', { signal }).then((data) => data.maps) : [],
    id ? api.get(`/api/racelines/${encodeURIComponent(id)}`, { signal }) : null,
  ]);
  return { map: maps.find((entry) => entry.id === mapId), line };
}

export function referenceLayer(line, values = line.v, unit = 'm/s', name = 'Reference speed') {
  return { x: [...line.x, line.x[0]], y: [...line.y, line.y[0]], values: [...values, values[0]], unit, name };
}

export function lapChoices(laps) {
  return [['all', 'All laps'], ...laps.map(({ lap, warmup }) => [String(lap), warmup ? `Lap ${lap} · Warm-up` : `Lap ${lap}`])];
}
