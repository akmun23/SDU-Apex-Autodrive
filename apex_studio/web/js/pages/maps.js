import { api } from '../core/api.js';
import { h } from '../core/dom.js';
import { formatNumber } from '../core/format.js';
import { trackReady } from '../core/store.js';
import { badge } from '../ui/badge.js';
import { card } from '../ui/card.js';
import { empty } from '../ui/empty.js';
import { skeleton } from '../ui/skeleton.js';
import { table } from '../ui/table.js';
import { facts, short, withUnit } from './runs/common.js';
import { detailHref, mapForLine } from './maps-model.js';

export const sourceBadge = (source) => badge(source === 'repo' ? 'Repository' : 'Workspace');
export const mapImageUrl = (id, theme) => `/api/maps/${encodeURIComponent(id)}/image?theme=${theme}`;

export async function mapCatalog(signal) {
  const [{ maps }, { racelines }] = await Promise.all([
    api.get('/api/maps', { signal }), api.get('/api/racelines', { signal }),
  ]);
  return { maps, racelines };
}

function mapTile(map, count, signal) {
  const fallback = h('span', { class: 'secondary', hidden: true }, 'Map image unavailable');
  const img = h('img', { alt: '', loading: 'lazy', onerror: () => { fallback.hidden = false; img.hidden = true; },
    onload: () => { fallback.hidden = true; img.hidden = false; } });
  function updateImage() {
    img.src = mapImageUrl(map.id, document.documentElement.dataset.theme === 'light' ? 'light' : 'dark');
  }
  const theme = new MutationObserver(updateImage);
  theme.observe(document.documentElement, { attributeFilter: ['data-theme'] });
  signal.addEventListener('abort', () => theme.disconnect(), { once: true });
  updateImage();
  return card({
    title: h('a', { class: 'table-link', href: detailHref(map.id) }, map.name),
    subtitle: sourceBadge(map.source),
    body: h('div', { class: 'maps-tile-body' },
      h('div', { class: 'maps-thumb' }, img, fallback),
      facts([
        ['Resolution', `${formatNumber(map.resolution, 4)} m/px`],
        ['Extent', `${map.size_m.map((size) => formatNumber(size, 2)).join(' × ')} m`],
        ['Racelines', formatNumber(count)],
      ])),
  });
}

function racelineTable(lines, maps, navigate) {
  function href(line) {
    const map = mapForLine(line, maps);
    return map && detailHref(map.id, [line.id]);
  }
  return table({ rows: lines, onRowClick: maps.length ? (line) => navigate(href(line)) : undefined,
    empty: empty({ icon: 'route', title: 'No racelines', text: 'Place a CSV in an accepted or candidate workspace folder.' }),
    columns: [
      { key: 'name', label: 'Raceline', render: (name, line) => href(line)
        ? h('a', { class: 'table-link', href: href(line) }, name) : name },
      { key: 'source', label: 'Source', render: sourceBadge },
      { key: 'lap_time_s', label: 'Lap time', numeric: true, render: (value) => withUnit(value, 's') },
      { key: 'length_m', label: 'Length', numeric: true, render: (value) => withUnit(value, 'm', 2) },
      { key: 'v_max', label: 'Max speed', numeric: true, render: (value) => withUnit(value, 'm/s', 2) },
      { key: 'max_abs_curvature', label: 'Max |κ|', numeric: true, render: (value) => withUnit(value, 'rad/m') },
      { key: 'sha256', label: 'SHA-256', render: (value) => h('code', { title: value }, short(value)) },
    ],
  });
}

function workspaceFolders({ root, zones }) {
  return card({
    title: 'Workspace folders',
    subtitle: h('span', null, 'Drop files into these paths under ', h('code', null, root), '.'),
    body: h('ul', { class: 'maps-folders' }, zones.map(({ name, path, hint, count }) => h('li', null,
      h('div', null, h('strong', null, name), h('code', null, path)),
      h('span', { class: 'secondary' }, hint), badge(`${count} ${count === 1 ? 'file' : 'files'}`)))),
  });
}

export default function mapsPage({ signal, setTitle, navigate }) {
  setTitle('Maps & lines');
  const content = h('div', { class: 'maps-stack' }, card({ body: skeleton({ label: 'Loading maps and racelines' }) }));
  const folders = h('div', { id: 'maps-workspace' }, card({ body: skeleton({ label: 'Loading workspace folders' }) }));
  const catalog = mapCatalog(signal).then(({ maps, racelines }) => {
    if (signal.aborted) return;
    const assigned = Map.groupBy(racelines, (line) => mapForLine(line, maps)?.id);
    content.replaceChildren(
      maps.length ? h('div', { class: 'maps-gallery' }, maps.map((map) => mapTile(map, assigned.get(map.id)?.length ?? 0, signal))) : card({
        body: empty({ icon: 'map', title: 'No maps', text: 'Place a map YAML and its image in the workspace maps folder.',
          action: h('button', { type: 'button', class: 'button button-primary',
            onclick: () => {
              folders.scrollIntoView({ block: 'center' });
              folders.focus({ preventScroll: true });
            } }, 'Workspace folders') }),
      }),
      card({ title: 'Racelines', body: racelineTable(racelines, maps, navigate) }));
  }).catch((error) => {
    if (!signal.aborted) content.replaceChildren(card({ title: 'Maps and racelines unavailable', body: error.message }));
  });
  const workspace = api.get('/api/maps/workspace', { signal }).then((data) => {
    if (!signal.aborted) folders.replaceChildren(workspaceFolders(data));
  }).catch((error) => {
    if (!signal.aborted) folders.replaceChildren(card({ title: 'Workspace folders unavailable', body: error.message }));
  });
  folders.tabIndex = -1;
  trackReady(signal, Promise.all([catalog, workspace]));
  return h('div', { class: 'maps-stack' },
    h('header', { class: 'page-heading' }, h('h1', null, 'Maps & lines'),
      h('p', { class: 'secondary' }, 'Inspect track maps, speed profiles and raceline geometry.')),
    content, folders);
}
