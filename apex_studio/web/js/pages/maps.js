import { api } from '../core/api.js';
import { h } from '../core/dom.js';
import { formatNumber } from '../core/format.js';
import { trackReady } from '../core/store.js';
import { badge } from '../ui/badge.js';
import { button } from '../ui/button.js';
import { card } from '../ui/card.js';
import { empty } from '../ui/empty.js';
import { skeleton } from '../ui/skeleton.js';
import { table } from '../ui/table.js';
import { facts, short, withUnit } from './runs/common.js';
import { addMap, addRaceline, removeMap, removeRaceline } from './maps-import.js';
import { detailHref, mapForLine } from './maps-model.js';

export const sourceBadge = (source) => badge(source === 'repo' ? 'Repository' : 'Workspace');
export const mapImageUrl = (id, theme) => `/api/maps/${encodeURIComponent(id)}/image?theme=${theme}`;

export async function mapCatalog(signal) {
  const [{ maps }, { racelines }] = await Promise.all([
    api.get('/api/maps', { signal }), api.get('/api/racelines', { signal }),
  ]);
  return { maps, racelines };
}

const removeButton = (onclick) => button({ label: 'Remove', variant: 'ghost', size: 'small', onclick });

function mapTile(map, count, signal, remove) {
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
    actions: map.source === 'workspace' ? removeButton(() => remove(map)) : null,
    body: h('div', { class: 'maps-tile-body' },
      h('div', { class: 'maps-thumb' }, img, fallback),
      facts([
        ['Resolution', `${formatNumber(map.resolution, 4)} m/px`],
        ['Extent', `${map.size_m.map((size) => formatNumber(size, 2)).join(' × ')} m`],
        ['Racelines', formatNumber(count)],
      ])),
  });
}

function racelineTable(lines, maps, navigate, { add, remove }) {
  function href(line) {
    const map = mapForLine(line, maps);
    return map && detailHref(map.id, [line.id]);
  }
  return table({ rows: lines, onRowClick: maps.length ? (line) => navigate(href(line)) : undefined,
    empty: empty({ icon: 'route', title: 'No racelines', text: 'Add a raceline CSV, or run the optimizer to create one.',
      action: button({ label: 'Add raceline', icon: 'plus', variant: 'primary', onclick: add }) }),
    columns: [
      { key: 'name', label: 'Raceline', render: (name, line) => href(line)
        ? h('a', { class: 'table-link', href: href(line) }, name) : name },
      { key: 'source', label: 'Source', render: sourceBadge },
      { key: 'lap_time_s', label: 'Lap time', numeric: true, render: (value) => withUnit(value, 's') },
      { key: 'length_m', label: 'Length', numeric: true, render: (value) => withUnit(value, 'm', 2) },
      { key: 'v_max', label: 'Max speed', numeric: true, render: (value) => withUnit(value, 'm/s', 2) },
      { key: 'max_abs_curvature', label: 'Max |κ|', numeric: true, render: (value) => withUnit(value, 'rad/m') },
      { key: 'sha256', label: 'SHA-256', render: (value) => h('code', { title: value }, short(value)) },
      { key: 'id', label: h('span', { class: 'sr-only' }, 'Actions'), sortable: false,
        render: (_, line) => line.source === 'workspace' ? removeButton(() => remove(line)) : null },
    ],
  });
}

export default function mapsPage({ signal, setTitle, navigate }) {
  setTitle('Maps & lines');
  const root = h('div', { class: 'maps-stack' });
  const content = h('div', { class: 'maps-stack' }, card({ body: skeleton({ label: 'Loading maps and racelines' }) }));
  const dialogs = {
    addMap: () => addMap({ root, onDone: load }), addRaceline: () => addRaceline({ root, onDone: load }),
    removeMap: (map) => removeMap({ root, map, onDone: load }), removeRaceline: (line) => removeRaceline({ root, line, onDone: load }),
  };

  function load() {
    return mapCatalog(signal).then(({ maps, racelines }) => {
      if (signal.aborted) return;
      const assigned = Map.groupBy(racelines, (line) => mapForLine(line, maps)?.id);
      content.replaceChildren(
        maps.length ? h('div', { class: 'maps-gallery' }, maps.map((map) =>
          mapTile(map, assigned.get(map.id)?.length ?? 0, signal, dialogs.removeMap))) : card({
          body: empty({ icon: 'map', title: 'No maps', text: 'Add a map image and its YAML file to start.',
            action: button({ label: 'Add map', icon: 'plus', variant: 'primary', onclick: dialogs.addMap }) }),
        }),
        card({ title: 'Racelines', body: racelineTable(racelines, maps, navigate,
          { add: dialogs.addRaceline, remove: dialogs.removeRaceline }) }));
    }).catch((error) => {
      if (!signal.aborted) content.replaceChildren(card({ title: 'Maps and racelines unavailable', body: error.message }));
    });
  }

  trackReady(signal, load());
  root.append(
    h('header', { class: 'page-heading maps-heading' },
      h('div', null, h('h1', null, 'Maps & lines'),
        h('p', { class: 'secondary' }, 'Inspect track maps, speed profiles and raceline geometry.')),
      h('div', { class: 'maps-actions' },
        button({ label: 'Add map', icon: 'plus', variant: 'primary', onclick: dialogs.addMap }),
        button({ label: 'Add raceline', icon: 'plus', onclick: dialogs.addRaceline }))),
    content);
  return root;
}
