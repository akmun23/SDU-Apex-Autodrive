import { lineChart } from '../../charts/chart.js';
import { nearestIndex } from '../../charts/decimate.js';
import { syncCursor } from '../../charts/sync.js';
import { api } from '../../core/api.js';
import { h } from '../../core/dom.js';
import { formatNumber } from '../../core/format.js';
import { systemState, trackReady } from '../../core/store.js';
import { toast } from '../../core/toast.js';
import { mapView } from '../../map/mapview.js';
import { badge, button, card, empty, skeleton } from '../../ui/primitives.js';
import { field, segmented, textInput } from '../../ui/form.js';
import { table } from '../../ui/table.js';
import { delta, facts, fixed, link, short, withUnit } from '../runs/common.js';
import { mapCatalog, sourceBadge } from './list.js';
import { LINE_LIMIT, METRICS, comparisonSeries, cornerBox, cornerHighlight, detailHref, lineColors,
  mapForLine, mapMetric, prepareLine, profileSeries, selectLine, selectedIds } from './model.js';

const DASHES = [[8, 4], [3, 5], [12, 4, 3, 4], [11, 6]];
const lineUrl = (id) => `/api/racelines/${encodeURIComponent(id)}`;
const queryString = (params) => new URLSearchParams(params).toString();
const backToMaps = () => link('All maps', '#/maps');
const mapEmpty = (title, text) => card({ body: empty({ icon: 'map', title, text, action: backToMaps() }) });

async function rawFile(path, signal) {
  const response = await fetch('/api/repo/raw?' + queryString({ path }), { signal });
  if (!response.ok) return null;
  if (response.headers.get('Content-Type')?.startsWith('application/octet-stream')) return response.blob();
  const data = await response.json();
  if (data.truncated) throw new Error('This CSV exceeds the repository file size limit.');
  return null;
}

async function downloadFile(line, signal) {
  if (line.source === 'repo') return rawFile(line.path, signal);

  await systemState.load();
  if (signal.aborted) return null;
  const system = systemState.value.data;
  if (!system) return null;
  const repo = system.repo.root.replace(/\/$/, '');
  const workspace = system.workspace.root;
  if (workspace !== repo && !workspace.startsWith(repo + '/')) return null;
  const prefix = workspace.slice(repo.length).replace(/^\//, '');
  return rawFile([prefix, line.path].filter(Boolean).join('/'), signal);
}

function downloadButton(line, signal) {
  return button({ label: 'Download CSV', size: 'small', onclick: async (event) => {
    const control = event.currentTarget;
    control.disabled = true;
    control.setAttribute('aria-busy', 'true');
    try {
      const file = await downloadFile(line, signal);
      if (signal.aborted) return;
      if (!file) throw new Error('The original CSV is available at its source path.');
      const url = URL.createObjectURL(file);
      h('a', { href: url, download: line.path.split('/').at(-1) }).click();
      setTimeout(() => URL.revokeObjectURL(url), 0);
    } catch (error) {
      if (!signal.aborted) toast(error.message, 'warn');
    } finally {
      control.disabled = false;
      control.removeAttribute('aria-busy');
    }
  } });
}

function statsCard(line, signal) {
  const path = h('code', null, line.path);
  return card({
    title: line.label, actions: sourceBadge(line.source),
    body: h('div', { class: 'maps-stats' },
      facts([
        ['Length', withUnit(line.length_m, 'm', 2)],
        ['Lap time', withUnit(line.lap_time_s ?? line.analysis?.lap_time_s, 's')],
        ['Min speed', withUnit(line.v_min, 'm/s', 2)],
        ['Mean speed', withUnit(line.v_mean, 'm/s', 2)],
        ['Max speed', withUnit(line.v_max, 'm/s', 2)],
        ['Max |κ|', withUnit(line.max_abs_curvature, 'rad/m')],
        ['Points', formatNumber(line.points, 0)],
        ['SHA-256', h('code', { title: line.sha256 }, short(line.sha256))],
      ]),
      h('div', { class: 'maps-source-path' }, h('span', { class: 'label' }, 'Source path'),
        line.source === 'repo' ? h('a', { class: 'table-link', href: '#/repo/file?' + queryString({ path: line.path }) }, path) : path),
      h('div', { class: 'maps-actions' },
        link('Use in simulator', `#/sim?${queryString({ raceline: line.id })}`, 'primary'),
        downloadButton(line, signal))),
  });
}

function sectorsCard(sectors) {
  return card({ title: 'Sector times',
    body: h('ul', { class: 'maps-sectors' }, sectors.map((sector) => h('li', null,
      h('span', { class: 'label' }, `Sector ${sector.index}`), h('strong', null, withUnit(sector.time_s, 's')),
      h('span', { class: 'secondary' }, withUnit(sector.mean_speed_mps, 'm/s', 2))))) });
}

function cornersCard(corners, choose) {
  const status = h('p', { class: 'maps-chart-note', role: 'status' });
  const body = table({
    rows: corners, sort: false, onRowClick(corner) {
      choose(corner);
      status.textContent = `Corner ${corner.index} · ${withUnit(corner.s_m, 'm', 1)}`;
      [...body.querySelectorAll('tbody tr')].forEach((row, i) => { row.dataset.active = corners[i] === corner; });
    },
    empty: empty({ icon: 'route', title: 'No corners meet the curvature threshold' }),
    columns: [
      { key: 'index', label: '#' },
      { key: 'kind', label: 'Kind', render: (kind) => badge(kind[0].toUpperCase() + kind.slice(1)) },
      { key: 'side', label: 'Side', render: (side) => side[0].toUpperCase() + side.slice(1) },
      { key: 'radius_m', label: 'Radius', numeric: true, render: (value) => fixed(value, 2) },
      { key: 'min_speed_mps', label: 'Min', numeric: true, render: (value) => fixed(value, 2) },
      { key: 'entry_speed_mps', label: 'Entry', numeric: true, render: (value) => fixed(value, 2) },
      { key: 'exit_speed_mps', label: 'Exit', numeric: true, render: (value) => fixed(value, 2) },
    ],
  });
  return card({ title: 'Corners', subtitle: corners.length ? 'Radius in m · Speeds in m/s' : null,
    body: h('div', { class: 'maps-corners' }, body, status) });
}

function trackInspector(map, available, query, signal) {
  let ids = selectedIds(available, query.get('lines'), map.id);
  let metric = Object.hasOwn(METRICS, query.get('color')) ? query.get('color') : 'speed';
  let comparing = ids.length === 2 && query.get('compare') === '1';
  let colors = new Map(), lines = [], profilePlots = [], comparisonPlots = [], pin, markers = [];
  let selection, comparison, disconnect, publishCursor, alignment;
  const cache = new Map();
  const mapLegend = h('p', { class: 'maps-chart-note', hidden: true }, 'H marks a hairpin.');
  const view = mapView({ map, signal, title: 'Track map', onHover(layer, i) {
    const arc = layer?.line.s[i] ?? null;
    setMapCursor(arc, layer?.line, i);
    const primary = lines[0];
    const shared = alignment?.mode === 'shared_gate';
    publishCursor?.(shared && Number.isFinite(arc)
      ? layer.line === primary ? (arc - alignment.a_start_m + primary.length_m) % primary.length_m : null
      : arc);
  } });
  const mapCursor = {
    setCursor(x) {
      const primary = lines[0];
      const shared = alignment?.mode === 'shared_gate';
      setMapCursor(shared && Number.isFinite(x) && primary ? (x + alignment.a_start_m) % primary.length_m : x);
    },
    onCursor(listener) {
      publishCursor = listener;
      return () => { publishCursor = undefined; };
    },
  };
  const labels = Map.groupBy(available, ({ name }) => name);
  const label = (line) => labels.get(line.name).length > 1 ? `${line.name} · ${line.path}` : line.name;
  const count = h('span', { class: 'secondary', role: 'status' });
  const noMatch = h('p', { class: 'secondary', hidden: true }, 'No racelines match your search.');
  const compareButton = button({ label: 'Compare', size: 'small', onclick: () => {
    comparing = !comparing;
    reflectState();
    buildComparison();
  } });
  const choices = available.map((line) => {
    const control = h('input', { type: 'checkbox', onchange: (event) => {
      ids = selectLine(ids, line.id, event.currentTarget.checked);
      if (ids.length !== 2) comparing = false;
      reflectState();
      buildSelection();
    } });
    const primary = h('span', { class: 'maps-primary', hidden: true }, 'Primary');
    return { line, control, primary, item: h('li', null, h('label', null, control,
      h('span', null, label(line), primary), sourceBadge(line.source))) };
  });
  const search = textInput({ type: 'search', oninput: (event) => {
    const value = event.currentTarget.value.toLowerCase().trim();
    for (const { line, item } of choices) item.hidden = !label(line).toLowerCase().includes(value)
      && !line.path.toLowerCase().includes(value);
    noMatch.hidden = choices.some(({ item }) => !item.hidden);
  } });
  const selector = card({ title: 'Racelines', actions: compareButton,
    body: available.length ? h('div', { class: 'maps-selector' },
      field({ label: 'Search racelines', input: search }), count,
      h('ul', { class: 'maps-choices' }, choices.map(({ item }) => item)), noMatch)
      : empty({ icon: 'route', title: 'No racelines for this map' }) });
  const side = h('div', { class: 'maps-stack' });
  const profiles = h('section', { class: 'maps-stack', 'aria-label': 'Raceline profiles' });
  const comparisons = h('section', { class: 'maps-stack', 'aria-label': 'Raceline comparison', hidden: true });
  const metricControl = segmented({ label: 'Map colour', value: metric,
    options: Object.entries(METRICS).map(([value, { label }]) => ({ value, label: value === 'accel' ? 'Acceleration' : label })),
    onChange(value) {
      metric = value;
      reflectState();
      setLayers();
    },
  });

  function reflectState() {
    history.replaceState(history.state, '', detailHref(map.id, ids, metric, comparing));
  }
  function updateControls(loading = false) {
    for (const { line, control, primary } of choices) {
      control.checked = ids.includes(line.id);
      control.disabled = ids.length >= LINE_LIMIT && !control.checked;
      primary.hidden = line.id !== (lines[0]?.id ?? ids[0]);
    }
    count.textContent = `${ids.length} of ${LINE_LIMIT} selected`;
    compareButton.hidden = ids.length !== 2;
    compareButton.disabled = loading;
    compareButton.setAttribute('aria-pressed', String(comparing));
  }
  function setLayers() {
    view.setLayers(lines.map((line, index) => {
      const colour = colors.get(line.id);
      const data = index === 0 ? mapMetric(line, metric) : null;
      return {
        line, x: line.x, y: line.y, closed: true, color: colour, width: index === 0 ? 3 : 2.5,
        name: data?.domain ? `${line.label} · ${data.label}` : line.label,
        values: data?.values, unit: data?.unit, domain: data?.domain, ramp: data?.ramp,
        dash: index ? DASHES[colour - 1] : undefined,
        readout: (i) => [
          `s  ${withUnit(line.s[i], 'm', 2)}`, `v  ${withUnit(line.v[i], 'm/s', 2)}`,
          `κ  ${withUnit(line.kappa[i], 'rad/m')}`, `a lateral  ${withUnit(line.lat[i], 'm/s²', 2)}`,
        ],
      };
    }));
  }
  function setMapCursor(x, line = lines[0], index) {
    if (!Number.isFinite(x) || !line) {
      view.setMarkers(markers);
      return;
    }
    const i = index ?? nearestIndex(line.s, x);
    view.setMarkers([...markers, { x: line.x[i], y: line.y[i], kind: 'cursor' }]);
  }
  function setMarkers() {
    const primary = lines[0];
    const corners = primary?.corners ?? [];
    mapLegend.hidden = !corners.some(({ kind }) => kind === 'hairpin');
    markers = primary ? [
      ...corners.map((corner) => ({
        x: corner.x, y: corner.y, kind: 'corner', active: corner === pin,
        label: corner.kind === 'hairpin' ? `H${corner.index}` : String(corner.index), hairpin: corner.kind === 'hairpin',
      })),
      alignment?.mode === 'shared_gate'
        ? { x: alignment.x, y: alignment.y, kind: 'start', label: 'Shared comparison gate' }
        : { x: primary.x[0], y: primary.y[0], kind: 'start', label: 'Primary file start' },
    ] : [];
    view.setMarkers(markers);
  }
  function sync() {
    disconnect?.();
    const plots = comparing ? comparisonPlots : profilePlots;
    disconnect = syncCursor([...plots, mapCursor]);
    const mark = !comparing && pin && cornerHighlight(lines[0], pin);
    for (const plot of plots) plot.setHighlight(mark);
  }
  function focusCorner(corner) {
    pin = corner;
    view.focusBounds(cornerBox(lines[0], corner));
    setMarkers();
    const mark = cornerHighlight(lines[0], pin);
    for (const plot of profilePlots) plot.setHighlight(mark);
  }
  function plotsFor(specs, scope) {
    return specs.map((options) => lineChart({ xLabel: 'Arc length (m)', ...options, signal: scope }));
  }

  async function loadLine(id, scope) {
    if (cache.has(id)) return cache.get(id);
    const [geometry, analysis] = await Promise.allSettled([
      api.get(lineUrl(id), { signal: scope }), api.get(lineUrl(id) + '/analysis', { signal: scope }),
    ]);
    if (geometry.status === 'rejected') return { error: geometry.reason.message };
    const analytical = analysis.value;
    const line = prepareLine(geometry.value, analytical);
    const result = { line: { ...line, label: label(line), analysis: analytical },
      error: analysis.status === 'rejected' ? analysis.reason.message : null };
    if (!scope.aborted && (analytical || analysis.reason?.code === 'raceline_incomplete')) cache.set(id, result);
    return result;
  }

  async function buildSelection() {
    selection?.abort();
    comparison?.abort();
    selection = new AbortController();
    const scope = selection.signal;
    colors = lineColors(ids, colors);
    lines = []; profilePlots = []; comparisonPlots = []; pin = null; alignment = null;
    setLayers(); setMarkers(); sync();
    comparisons.hidden = true;
    comparisons.replaceChildren();
    profiles.replaceChildren();
    updateControls(Boolean(ids.length));
    if (!ids.length) {
      side.replaceChildren(available.length ? card({ body: empty({
        icon: 'route', title: 'Select a raceline', text: 'Choose a line to inspect its speed, sectors and corners.',
      }) }) : null);
      view.fit();
      return;
    }
    side.replaceChildren(card({ body: skeleton({ label: 'Loading racelines' }) }));
    const selected = ids;
    const results = await Promise.all(selected.map((id) => loadLine(id, scope)));
    if (scope.aborted) return;
    lines = results.flatMap(({ line }) => line ? [line] : []);
    const primary = lines[0];
    setLayers(); setMarkers(); view.fit();
    const errors = results.flatMap(({ error }, i) => error
      ? [card({ title: `${label(available.find(({ id }) => id === selected[i]))} · Data unavailable`, body: error })] : []);
    side.replaceChildren(...[
      primary && statsCard(primary, signal),
      primary?.analysis && sectorsCard(primary.analysis.sectors),
      primary?.analysis && cornersCard(primary.corners, focusCorner),
      ...errors,
    ].filter(Boolean));
    if (primary) {
      const specs = profileSeries(lines, colors);
      profilePlots = plotsFor(specs, scope);
      profiles.replaceChildren(
        h('header', null, h('h2', { class: 'section-title' }, 'Raceline profiles'),
          specs[2].regions.length ? h('p', { class: 'maps-chart-note' }, `Shaded spans mark braking on ${primary.label}.`) : null),
        ...profilePlots.map(({ el }) => el));
    }
    updateControls();
    sync();
    return buildComparison();
  }

  async function buildComparison() {
    comparison?.abort();
    comparisonPlots = [];
    sync();
    comparisons.hidden = !comparing;
    profiles.hidden = comparing;
    alignment = null;
    setMarkers();
    if (!comparing) {
      comparisons.replaceChildren();
      return;
    }
    comparison = new AbortController();
    const scope = comparison.signal;
    comparisons.replaceChildren(card({ body: skeleton({ label: 'Loading comparison' }) }));
    try {
      const data = await api.get('/api/racelines/compare?' + queryString({ a: ids[0], b: ids[1] }), { signal: scope });
      if (scope.aborted) return;
      alignment = data.alignment;
      setMarkers();
      const shared = alignment?.mode === 'shared_gate';
      const xLabel = shared ? 'Distance from shared gate on A (m)' : 'Distance from A’s first CSV point (m)';
      const compared = (title, unit, field) => ({ title, unit, series: [
        { name: 'A', x: data.s, y: data[field + '_a'], color: colors.get(data.a.id) },
        { name: 'B', x: data.s, y: data[field + '_b'], color: colors.get(data.b.id) },
      ] });
      const aligned = [compared('Compared speed', 'm/s', 'v'),
        compared('Compared curvature', 'rad/m', 'kappa'), compared('Compared acceleration', 'm/s²', 'ax')];
      comparisonPlots = plotsFor([...aligned, ...comparisonSeries(data)].map((plot) => ({ ...plot, xLabel })), scope);
      comparisons.replaceChildren(card({ title: 'Comparison',
        subtitle: `A · ${label(available.find(({ id }) => id === data.a.id))}   /   B · ${label(available.find(({ id }) => id === data.b.id))}`,
        body: h('div', { class: 'maps-stats' }, facts([
          ['Lap time delta', Number.isFinite(data.lap_time_delta_s) ? `${delta(data.lap_time_delta_s)} s` : '—'],
          ['Max |offset|', withUnit(data.max_abs_offset_m, 'm')],
        ]), h('p', { class: 'maps-chart-note' },
          shared ? 'Both lines start where they cross the same gate. They can cross at different positions across the track. The other track gates keep the sections aligned.'
            : 'No verified shared gate for this map. The starting points are matched approximately, so local differences may be shifted.'),
        h('p', { class: 'maps-chart-note' }, 'Positive deltas mean B is faster in speed, left of A in position, or slower in elapsed time.')) }),
      ...comparisonPlots.map(({ el }) => el));
      sync();
    } catch (error) {
      if (!scope.aborted) comparisons.replaceChildren(card({ title: 'Comparison unavailable', body: error.message }));
    }
  }

  signal.addEventListener('abort', () => { selection?.abort(); comparison?.abort(); disconnect?.(); }, { once: true });
  const el = h('div', { class: 'maps-stack' },
    h('div', { class: 'maps-detail-layout' },
      h('div', { class: 'maps-map' }, h('div', { class: 'maps-map-tools' }, h('span', { class: 'label' }, 'Map colour'), metricControl),
        view.el, mapLegend),
      h('aside', { class: 'maps-stack', 'aria-label': 'Raceline inspection' }, selector, side)),
    profiles, comparisons);
  return { el, ready: buildSelection() };
}

export default function mapsDetail({ params, query, signal, setTitle }) {
  setTitle('Maps & lines');
  const root = h('div', { class: 'maps-stack' }, card({ body: skeleton({ label: 'Loading track map' }) }));
  const ready = mapCatalog(signal).then(({ maps, racelines }) => {
    if (signal.aborted) return;
    const map = maps.find(({ id }) => id === params.id);
    if (!map) {
      root.replaceChildren(mapEmpty('Map unavailable', 'Choose a map from the gallery.'));
      return;
    }
    setTitle(map.name);
    const available = racelines.filter((line) => mapForLine(line, maps)?.id === map.id);
    const inspector = trackInspector(map, available, query, signal);
    root.replaceChildren(h('header', { class: 'maps-detail-heading' },
      h('div', null, h('h1', null, map.name), h('p', { class: 'secondary' },
        `${map.size_m.map((size) => formatNumber(size, 2)).join(' × ')} m · ${formatNumber(map.resolution, 4)} m/px`)),
      backToMaps()), inspector.el);
    return inspector.ready;
  }).catch((error) => {
    if (!signal.aborted) root.replaceChildren(mapEmpty('Map unavailable', error.message));
  });
  trackReady(signal, ready);
  return root;
}
